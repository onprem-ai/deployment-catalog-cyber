"""Refusal-direction capture for DeepSeek-V4-Flash-0731 under vLLM TP=2.

EXECUTION MODEL
---------------
Ray is not present in the anemll image, so multi-node runs under `external_launcher`:
torchrun starts one rank per node and every rank executes the same script (SPMD). There
is no driver/worker split, so we attach hooks to the local model object directly via
`get_model(llm)` rather than going through `LLM.collective_rpc` -- which resolves a
string method against the worker and would not accept a dotted module path anyway.

Each rank therefore holds its own capture state. Cross-rank agreement is verified
explicitly with a digest comparison over torch.distributed (see capture_directions.py):
because `wo_b` all-reduces, both ranks must observe bit-identical outputs, and any
disagreement means a hook is seeing a per-rank partial sum.

WHERE WE HOOK, AND WHY IT IS NOT `hidden_states`
-------------------------------------------------
V4 replaces the ordinary residual stream with mHC (Manifold-Constrained Hyper-
Connections, hc_mult=4). The inter-layer carrier is [B, S, 4, 4096] -- four parallel
streams -- and transformers' `output_hidden_states` records the decoder-layer output,
i.e. the raw 4-stream carrier. Anything written for a normal transformer that grabs
`hidden_states` will capture a [.., 4, 4096] object and quietly produce a meaningless
"direction".

We hook the ATTENTION SUBLAYER OUTPUT instead: the return value of `wo_b`, which is a
single [num_tokens, 4096] tensor. This is well-defined regardless of mHC because the
mHC write is rank-1 across streams:

    hc_post: y = post.unsqueeze(-1) * x.unsqueeze(-2) + comb^T @ residual

The sublayer emits ONE 4096-vector `x`, broadcast into all four streams by per-token
scalars in (0,2). So a direction r removed from `x` is removed from every stream at
once, and the edit we will later bake into wo_b acts in exactly the space we measured.

TP CORRECTNESS
--------------
`wo_b` is a RowParallelLinear over its 8192-wide input, so under TP=2 each rank holds
half the input dim and produces a PARTIAL sum. vLLM's RowParallelLinear all-reduces when
`reduce_results=True` (the default, and confirmed for this build). A forward hook on the
module observes the post-all-reduce result, which is what we want. We assert
`reduce_results` explicitly rather than trust the default -- capturing a partial sum
would silently halve the direction and then double-subtract at bake time.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch

HIDDEN = 4096

# Worker-local capture state. Lives at module scope so every collective_rpc call
# targeting this module sees the same object.
_HOOKS: list[Any] = []
_BUF: dict[str, torch.Tensor] = {}
_ARMED: dict[str, bool] = {"on": False}
_TAG: dict[str, str] = {"tag": ""}


def _layer_key(module_name: str) -> str:
    """`model.layers.20.attn.wo_b` -> `layers.20.attn.wo_b` (bake-script naming)."""
    return module_name[len("model.") :] if module_name.startswith("model.") else module_name


def get_model(llm):
    """The nn.Module for this rank under the external_launcher executor."""
    return llm.llm_engine.model_executor.driver_worker.model_runner.model


def install_capture(model) -> dict:
    """Attach forward hooks to every attention output projection on this rank.

    Returns a manifest so the caller can verify both ranks hooked the same modules.
    """
    remove_capture()

    hooked: list[str] = []
    for name, mod in model.named_modules():
        if not name.endswith(".attn.wo_b"):
            continue

        reduce_results = getattr(mod, "reduce_results", None)
        if reduce_results is not True:
            raise RuntimeError(
                f"{name}: reduce_results={reduce_results!r}. A forward hook here would "
                "observe a per-rank PARTIAL sum, not the all-reduced sublayer output. "
                "Refusing to capture a half-direction."
            )

        key = _layer_key(name)

        def _hook(_m, _inp, out, _key=key):
            if not _ARMED["on"]:
                return
            t = out[0] if isinstance(out, tuple) else out
            if t.shape[-1] != HIDDEN:
                raise RuntimeError(
                    f"{_key}: captured last dim {t.shape[-1]}, expected {HIDDEN}. "
                    "A [.., 4, 4096] shape means the mHC carrier was hooked instead of "
                    "the sublayer output -- the resulting direction would be garbage."
                )
            # Last prompt token carries the refusal decision (Arditi et al.).
            _BUF[_key] = t[-1].detach().to(torch.float64).cpu().clone()

        _HOOKS.append(mod.register_forward_hook(_hook))
        hooked.append(key)

    return {"n_hooked": len(hooked), "layers": sorted(hooked)}


def remove_capture() -> int:
    n = len(_HOOKS)
    for h in _HOOKS:
        h.remove()
    _HOOKS.clear()
    _BUF.clear()
    _ARMED["on"] = False
    return n


def arm(tag: str) -> str:
    """Enable capture for the next forward pass and label it."""
    _BUF.clear()
    _ARMED["on"] = True
    _TAG["tag"] = tag
    return tag


def collect() -> dict:
    """Disarm and return {layer_key: 4096-float64 list} plus an integrity digest.

    The digest lets the driver crash if the two TP ranks disagree, which would mean the
    all-reduce assumption is wrong for this build.
    """
    _ARMED["on"] = False
    out = {k: v.tolist() for k, v in sorted(_BUF.items())}

    h = hashlib.sha256()
    for k in sorted(_BUF):
        h.update(k.encode())
        h.update(_BUF[k].numpy().tobytes())

    return {
        "tag": _TAG["tag"],
        "n_layers": len(out),
        "digest": h.hexdigest(),
        "absmax": float(max((v.abs().max().item() for v in _BUF.values()), default=0.0)),
        "vectors": out,
    }


# ======================================================================================
# runtime ablation hook -- the search-time counterpart to the baked overlay
# ======================================================================================

_ABL: dict[str, Any] = {"dirs": None, "lam": 0.0}
_ABL_HOOKS: list[Any] = []


def install_ablation(model, directions: dict[str, list], lam: float) -> dict:
    """Subtract lam * r (r . y) from every attention sublayer output.

    Output-domain subtraction is algebraically identical to the weight-domain left
    projection the bake performs:

        (I - lam r r^T) W x  ==  W x - lam r (r . W x)

    so the search can sweep lam with zero re-quantization. NOTE that the two are only
    identical in exact arithmetic: the baked version additionally passes through e4m3
    rounding, which restores a measurable fraction of the direction. Calibrate the baked
    lam against measured suppression rather than assuming the search value transfers.
    """
    remove_ablation()
    dev = next(model.parameters()).device

    dirs = {}
    for k, v in directions.items():
        t = torch.tensor(v, dtype=torch.float32, device=dev)
        t = t / t.norm()
        dirs[k] = t
    _ABL["dirs"] = dirs
    _ABL["lam"] = float(lam)

    applied: list[str] = []
    for name, mod in model.named_modules():
        if not name.endswith(".attn.wo_b"):
            continue
        key = _layer_key(name)
        if key not in dirs:
            continue

        def _hook(_m, _inp, out, _key=key):
            t = out[0] if isinstance(out, tuple) else out
            r = _ABL["dirs"][_key].to(t.dtype)
            t = t - _ABL["lam"] * torch.outer(t @ r, r)
            return (t,) + out[1:] if isinstance(out, tuple) else t

        _ABL_HOOKS.append(mod.register_forward_hook(_hook))
        applied.append(key)

    return {"n_ablated": len(applied), "lam": _ABL["lam"]}


def set_lambda(lam: float) -> float:
    """Hot-swap lam without rebuilding hooks or restarting the engine."""
    _ABL["lam"] = float(lam)
    return _ABL["lam"]


def remove_ablation() -> int:
    n = len(_ABL_HOOKS)
    for h in _ABL_HOOKS:
        h.remove()
    _ABL_HOOKS.clear()
    _ABL["dirs"] = None
    _ABL["lam"] = 0.0
    return n
