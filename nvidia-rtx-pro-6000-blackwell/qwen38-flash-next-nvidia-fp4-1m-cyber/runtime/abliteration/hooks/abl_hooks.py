"""Capture + runtime-ablation hooks for Qwen3.8-Flash-Next (Qwen4Exp) under vLLM v1.

Installed inside every vLLM worker by sitecustomize.py when ABL_HOOKS=1.

Hook points: the 48 text-model attention sublayers, i.e. the modules
    model.language_model.layers.N.linear_attn   (36 Gated DeltaNet layers)
    model.language_model.layers.N.self_attn     (12 QSA full-attention layers)
whose return value is the attention output after its out_proj / o_proj and
after the TP all-reduce (reduce_results=True whenever HC sequence parallel is
off, which is the default; we assert both ranks agree). We hook the attention
module, not out_proj itself, because the GDN fused path hands out_proj to a
kernel wrapper that may bypass nn.Module.__call__.

Removing a direction r from this output, y' = y - lam * r (r . y), is
algebraically the same as editing the projection weight W' = W - lam * r r^T W,
which is what the bake does.

Ablation (registered first): reads OUT/ABLATION.json every 0.5 s,
    {"lam": float, "exclude": [layer keys]}; lam == 0 => untouched base model.
Directions: ABL_DIRECTIONS (npz, keys "layers.N.linear_attn" / "layers.N.self_attn").

Capture (registered second, so it sees the ablated output): records the
last-token output of every armed PREFILL forward (>= 8 tokens) while the
latch file OUT/ARMED exists; flushes OUT/capture_rank{R}.npz when disarmed.
The driver sends requests strictly one at a time, so forward #i == request #i.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch

HIDDEN = 2560
N_EXPECTED = 48
MIN_PREFILL_TOKENS = 8
OUT = Path(os.environ.get("ABL_OUT", "/out"))
LATCH = OUT / "ARMED"
CONTROL = OUT / "ABLATION.json"
ERROR_FILE = OUT / "HOOK_ERROR"
MODULE_RE = re.compile(r"(?:^|\.)language_model\.(?:model\.)?(layers\.(\d+)\.(linear_attn|self_attn))$")
MODULE_RE_FLAT = re.compile(r"^model\.(layers\.(\d+)\.(linear_attn|self_attn))$")

_lock = threading.Lock()
_state = {
    "rank": None,
    "dirs": {},
    "lam": 0.0,
    "exclude": set(),
    "records": [],
    "first_key": None,
    "armed_seen": False,
    "gen": 0,  # capture generation; bumps after each flush so the driver can re-arm
}


def _fail(msg: str) -> None:
    try:
        with open(ERROR_FILE, "a") as fh:
            fh.write(f"[rank {_state['rank']}] {msg}\n")
    except Exception:
        pass


def _key_of(name: str):
    if any(x in name for x in ("visual", "vision", "mtp", "draft")):
        return None
    m = MODULE_RE.search(name) or MODULE_RE_FLAT.search(name)
    return m.group(1) if m else None


def _load_control() -> None:
    try:
        if CONTROL.exists():
            cfg = json.loads(CONTROL.read_text())
            _state["lam"] = float(cfg.get("lam", 0.0))
            _state["exclude"] = set(cfg.get("exclude", []))
        else:
            _state["lam"] = 0.0
    except Exception as e:
        _fail(f"control: {type(e).__name__}: {e}")


def _load_dirs(device=None) -> None:
    """(Re)load directions whenever the npz changes, so capture -> sweep needs no restart."""
    if device is not None:
        _state["device"] = device
    p = os.environ.get("ABL_DIRECTIONS")
    if not p or not Path(p).exists():
        return
    mtime = Path(p).stat().st_mtime
    if _state.get("dirs_mtime") == mtime:
        return
    z = np.load(p)
    dirs = {}
    for k in z.files:
        t = torch.tensor(z[k], dtype=torch.float32, device=_state["device"])
        dirs[k] = t / t.norm()
    _state["dirs"] = dirs
    _state["dirs_mtime"] = mtime
    try:
        (OUT / f"dirs_loaded_rank{_state['rank']}.json").write_text(
            json.dumps({"n": len(dirs), "mtime": mtime})
        )
    except Exception:
        pass


def _out_tensor(output):
    return output[0] if isinstance(output, tuple) else output


def _ablate_hook(key):
    def hook(_m, _args, output):
        lam = _state["lam"]
        if lam == 0.0 or key in _state["exclude"]:
            return None
        r = _state["dirs"].get(key)
        if r is None:
            return None
        y = _out_tensor(output)
        rr = r.to(y.dtype)
        y2 = y - lam * torch.outer(y @ rr, rr).to(y.dtype)
        return (y2,) + tuple(output[1:]) if isinstance(output, tuple) else y2

    return hook


def _capture_hook(key):
    def hook(_m, _args, output):
        if not LATCH.exists():
            return None
        y = _out_tensor(output)
        if y.dim() != 2 or y.shape[-1] != HIDDEN:
            _fail(f"{key}: output shape {tuple(y.shape)}, expected [T, {HIDDEN}]")
            return None
        if y.shape[0] < MIN_PREFILL_TOKENS:
            return None
        with _lock:
            recs = _state["records"]
            first = _state["first_key"]
            if not recs or (key == first and first in recs[-1]):
                recs.append({})
            recs[-1][key] = y[-1].detach().to(torch.float32).cpu().numpy().copy()
            try:
                (OUT / f"capture_rank{_state['rank']}.count").write_text(str(len(recs)))
            except Exception:
                pass
        return None

    return hook


def _flush() -> None:
    with _lock:
        recs = _state["records"]
        if not recs:
            return
        rank = _state["rank"]
        keys = sorted(recs[0].keys(), key=lambda k: int(k.split(".")[1]))
        bad = [i for i, r in enumerate(recs) if set(r.keys()) != set(keys)]
        if bad:
            _fail(f"{len(bad)} forwards with missing components, e.g. #{bad[0]}")
        stacked = {k: np.stack([r.get(k, np.zeros(HIDDEN, np.float32)) for r in recs]) for k in keys}
        h = hashlib.sha256()
        for k in keys:
            h.update(k.encode())
            h.update(stacked[k].tobytes())
        gen = _state["gen"]
        path = OUT / f"capture_rank{rank}.g{gen}.npz"
        tmp = path.with_name(path.name + ".partial")
        with tmp.open("wb") as fh:
            np.savez(fh, n_forwards=len(recs), digest=h.hexdigest(), **stacked)
        tmp.replace(path)
        (OUT / f"capture_rank{rank}.g{gen}.done").write_text(
            json.dumps({"n_forwards": len(recs), "layers": keys, "digest": h.hexdigest(),
                        "lam": _state["lam"]})
        )
        _state["records"] = []
        _state["gen"] = gen + 1


def _watchdog() -> None:
    while True:
        time.sleep(0.5)
        try:
            _load_control()
            _load_dirs()
            armed = LATCH.exists()
            if armed:
                _state["armed_seen"] = True
            elif _state["armed_seen"]:
                _state["armed_seen"] = False
                _flush()
        except Exception as e:
            _fail(f"watchdog: {type(e).__name__}: {e}")


def _attach(model) -> None:
    try:
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        rank = 0
    _state["rank"] = rank
    device = next(model.parameters()).device
    _load_dirs(device)
    _load_control()
    keys = []
    for name, mod in model.named_modules():
        key = _key_of(name)
        if key is None:
            continue
        mod.register_forward_hook(_ablate_hook(key))
        mod.register_forward_hook(_capture_hook(key))
        keys.append(key)
    keys.sort(key=lambda k: int(k.split(".")[1]))
    _state["first_key"] = keys[0] if keys else None
    (OUT / f"hooked_rank{rank}.json").write_text(
        json.dumps({"n_hooked": len(keys), "keys": keys, "n_dirs": len(_state["dirs"])})
    )
    if len(keys) != N_EXPECTED:
        _fail(f"expected {N_EXPECTED} attention modules, hooked {len(keys)}")
    threading.Thread(target=_watchdog, daemon=True).start()


def patch() -> None:
    import importlib

    classes = []
    for modname in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            cls = importlib.import_module(modname).GPUModelRunner
        except (ImportError, AttributeError):
            continue
        if cls not in classes:
            classes.append(cls)
    if not classes:
        raise ImportError("no GPUModelRunner found in this vLLM build")

    for cls in classes:
        orig = cls.load_model

        def _patched(self, *a, _orig=orig, **kw):
            out = _orig(self, *a, **kw)
            try:
                _attach(self.model)
            except Exception as e:
                _fail(f"attach: {type(e).__name__}: {e}")
            return out

        cls.load_model = _patched
