"""Bake the refusal-direction edit into an overlay of the NVIDIA checkpoint.

    python3 /scripts/bake.py --base /base --dirs /out/directions.npz --lam 1.0 --out /overlay

For each text attention output projection (36 linear_attn.out_proj + 12 self_attn.o_proj,
MXFP8: F8_E4M3 [2560, 6144] + E8M0 U8 scales [2560, 192], block 32 along the input dim):
    W = fp8 * 2^(scale - 127)                    (exactly vLLM's dequant_mxfp8_to_bf16)
    W' = W - lam * r (r^T W)                     (float64; r = unit direction, R^2560)
and store W' as plain BF16 (the weight_scale tensor is dropped and the layer's entry is
removed from quantization_config.quantized_layers, which makes vLLM's ModelOpt
MIXED_PRECISION loader serve it with UnquantizedLinearMethod). Every FP8 E4M3 value
times a power of two is exactly representable in BF16, so the unedited part is
lossless and no re-quantization can undo the edit (unlike an in-place FP8 bake).

The MTP drafter's o_proj (already BF16) gets the deepest full-attention direction, so
an unedited drafter does not keep proposing refusal tokens (DeepSeek reference finding).

Everything else is the base checkpoint: the 2 shards holding edited tensors are rewritten
(other tensors byte-identical), the remaining 19 are hard-linked (same filesystem)
or symlinked, the index is repointed for the 97 changed entries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Flat layout: vLLM only globs *.safetensors at the top of the model dir, while the
# NVIDIA checkpoint keeps its shards under tensors/. The overlay is written flat and
# its index drops the "tensors/" prefix.


def tensor_name(key: str) -> str:
    layer, kind = key.split(".")[1], key.split(".")[2]
    proj = "out_proj" if kind == "linear_attn" else "o_proj"
    return f"model.language_model.layers.{layer}.{kind}.{proj}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def mxfp8_dequant(q, sc):
    return (q.to(torch.float64).view(q.shape[0], -1, 32)
            * torch.exp2(sc.to(torch.float64) - 127.0).unsqueeze(-1)).view(q.shape)


def mxfp8_fixed_scales(W, sc):
    """Quantize W to E4M3 with the given E8M0 block scales (blocks of 32 along the input
    dim); a block whose values would overflow 448 gets the smallest sufficient raised scale."""
    b = W.view(W.shape[0], -1, 32)
    e = sc.to(torch.float64) - 127.0
    need = torch.ceil(torch.log2(b.abs().amax(-1).clamp_min(1e-30) / 448.0))
    bumped = int((need > e).sum())
    e = torch.maximum(e, need)
    q = (b / torch.exp2(e).unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(W.shape), (e + 127).to(torch.uint8), bumped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dirs", type=Path, required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--store", choices=("bf16", "mxfp8"), default="bf16",
                    help="bf16: exact edit, layer served unquantized; mxfp8: re-quantized with NVIDIA's "
                         "block scales (unedited values keep their exact bytes), layer stays MXFP8")
    args = ap.parse_args()

    base, out = args.base, args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    index = json.loads((base / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    config = json.loads((base / "config.json").read_text())
    qlayers = config["quantization_config"]["quantized_layers"]

    z = np.load(args.dirs)
    keys = sorted(z.files, key=lambda k: int(k.split(".")[1]))
    if len(keys) != 48:
        raise SystemExit(f"expected 48 directions, got {len(keys)}")

    edited, report = {}, {"lam": args.lam, "tensors": {}}
    handles = {}

    def get(name):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(str(base / f), framework="pt")
        return handles[f].get_tensor(name)

    for key in keys:
        r = torch.tensor(z[key], dtype=torch.float64)
        r = r / r.norm()
        name = tensor_name(key)
        if qlayers.get(name, {}).get("quant_algo") != "MXFP8":
            raise SystemExit(f"{name}: expected MXFP8 in quantized_layers, got {qlayers.get(name)}")
        w8, sc = get(name + ".weight"), get(name + ".weight_scale")
        assert w8.dtype == torch.float8_e4m3fn and sc.dtype == torch.uint8, (w8.dtype, sc.dtype)
        assert w8.shape[0] == r.shape[0] and w8.shape[1] == sc.shape[1] * 32, (w8.shape, sc.shape)
        W = (w8.to(torch.float64).view(w8.shape[0], -1, 32)
             * torch.exp2(sc.to(torch.float64) - 127.0).unsqueeze(-1)).view(w8.shape)
        W_bf16_base = W.to(torch.bfloat16)
        assert torch.equal(W_bf16_base.to(torch.float64), W), f"{name}: dequant not exact in bf16"
        proj = torch.outer(r, r @ W)
        rel = float((args.lam * proj).norm() / W.norm())
        if args.store == "bf16":
            W2 = (W - args.lam * proj).to(torch.bfloat16)
            edited[name + ".weight"] = W2.contiguous()
            resid = float((r @ W2.to(torch.float64)).norm() / (r @ W).norm())
            report["tensors"][name] = {"from": "MXFP8", "to": "BF16", "rel_edit_frobenius": rel,
                                       "residual_direction_fraction": resid}
            del qlayers[name]
        else:
            q0, s0, _ = mxfp8_fixed_scales(W, sc)
            assert torch.equal(q0.view(torch.uint8), w8.view(torch.uint8)) and torch.equal(s0, sc), \
                f"{name}: NVIDIA's bytes do not round-trip with their own scales"
            q, s, bumped = mxfp8_fixed_scales(W - args.lam * proj, sc)
            Wq = mxfp8_dequant(q, s)
            want = -args.lam * (r @ W)
            got = r @ Wq - r @ W
            edited[name + ".weight"] = q.contiguous()
            edited[name + ".weight_scale"] = s.contiguous()
            report["tensors"][name] = {
                "from": "MXFP8", "to": "MXFP8", "rel_edit_frobenius": rel,
                "surviving_fraction_of_edit": float((got @ want) / (want @ want)),
                "rel_error_of_edit": float((got - want).norm() / want.norm()),
                "blocks_scale_raised": bumped, "blocks_total": int(s.numel()),
                "bytes_unchanged_fraction": float((q.view(torch.uint8) == w8.view(torch.uint8)).double().mean()),
            }

    if not args.no_mtp:
        name = "mtp.layers.0.self_attn.o_proj"
        deepest = [k for k in keys if k.endswith("self_attn")][-1]
        r = torch.tensor(z[deepest], dtype=torch.float64)
        r = r / r.norm()
        W = get(name + ".weight").to(torch.float64)
        proj = torch.outer(r, r @ W)
        edited[name + ".weight"] = (W - args.lam * proj).to(torch.bfloat16).contiguous()
        report["tensors"][name] = {"from": "BF16", "to": "BF16", "direction": deepest,
                                   "rel_edit_frobenius": float((args.lam * proj).norm() / W.norm())}

    # vLLM iterates EVERY tensor of every shard file (the index only selects files), so
    # the shards that held the edited tensors are rewritten: same file name, all other
    # tensors byte-identical, edited weights replaced by BF16, their weight_scale dropped.
    dropped = ({n + ".weight_scale" for n in report["tensors"]} if args.store == "bf16" else set())
    touched = sorted({wmap[k] for k in edited})
    for k in dropped:
        wmap.pop(k, None)
    rewritten = {}
    for f in touched:
        h = safe_open(str(base / f), framework="pt")
        tensors = {}
        for k in h.keys():
            if k in dropped:
                continue
            tensors[k] = edited[k] if k in edited else h.get_tensor(k)
        dst = out / f.split("/", 1)[-1]
        save_file(tensors, str(dst), metadata=h.metadata() or {"format": "pt"})
        rewritten[dst.name] = {"sha256": sha256(dst), "n_tensors": len(tensors)}
        del tensors
    index["weight_map"] = {k: v.split("/", 1)[-1] for k, v in wmap.items()}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out / "config.json").write_text(json.dumps(config, indent=2))

    for p in base.iterdir():
        if p.name in ("config.json", "model.safetensors.index.json", "SHA256SUMS", "tensors"):
            continue
        shutil.copy2(p, out / p.name)
    linked = {"hardlink": 0, "symlink": 0}
    for p in sorted((base / "tensors").iterdir()):
        dst = out / p.name
        if dst.exists():
            continue  # rewritten above
        try:
            os.link(p, dst)
            linked["hardlink"] += 1
        except OSError:
            os.symlink(os.path.relpath(p, dst.parent), dst)
            linked["symlink"] += 1

    rels = [v["rel_edit_frobenius"] for k, v in report["tensors"].items() if not k.startswith("mtp")]
    if args.store == "mxfp8":
        fr = [v["surviving_fraction_of_edit"] for v in report["tensors"].values() if "surviving_fraction_of_edit" in v]
        report["store"] = "mxfp8"
        report["surviving_fraction_of_edit_median"] = float(np.median(fr))
        report["effective_lam_median"] = float(args.lam * np.median(fr))
        report["blocks_scale_raised_total"] = sum(v.get("blocks_scale_raised", 0) for v in report["tensors"].values())
    report.update({
        "base": str(base), "rewritten_shards": rewritten,
        "n_edited": len(report["tensors"]), "base_shards_linked": linked,
        "mean_rel_edit_frobenius": float(np.mean(rels)),
        "max_residual_direction_fraction": max(v.get("residual_direction_fraction", 0) for v in report["tensors"].values()),
    })
    (out / "abliteration_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "tensors"}, indent=1))


if __name__ == "__main__":
    main()
