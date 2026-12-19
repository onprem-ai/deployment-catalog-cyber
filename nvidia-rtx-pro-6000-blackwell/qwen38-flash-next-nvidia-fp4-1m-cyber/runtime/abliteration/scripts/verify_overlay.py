"""Verify a baked overlay against the base checkpoint (CPU only).

    python3 /scripts/verify_overlay.py --base /base --overlay /overlay

Checks: (1) the index covers exactly the tensors present in the overlay's shard files,
(2) in the rewritten shards every non-edited tensor is byte-identical to the base,
(3) edited tensors are BF16 with the base shape and their weight_scale is gone,
(4) their layers are no longer in quantization_config.quantized_layers,
(5) every other shard file is the same inode / bytes as the base.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--overlay", type=Path, required=True)
    a = ap.parse_args()
    rep = json.loads((a.overlay / "abliteration_report.json").read_text())
    edited = {n + ".weight" for n in rep["tensors"]}
    scales = {n + ".weight_scale" for n in rep["tensors"] if not n.startswith("mtp")}
    bidx = json.loads((a.base / "model.safetensors.index.json").read_text())["weight_map"]
    oidx = json.loads((a.overlay / "model.safetensors.index.json").read_text())["weight_map"]
    problems = []

    present = {}
    for f in sorted(a.overlay.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                if k in present:
                    problems.append(f"duplicate tensor {k} in {f.name} and {present[k]}")
                present[k] = f.name
    if set(present) != set(oidx):
        problems.append(f"index/file mismatch: {len(set(oidx) - set(present))} indexed-not-present, "
                        f"{len(set(present) - set(oidx))} present-not-indexed")
    for k, f in oidx.items():
        if present.get(k) != f:
            problems.append(f"{k}: index says {f}, found in {present.get(k)}")
            break
    if set(bidx) - scales != set(oidx):
        problems.append("overlay tensor set != base tensor set minus dropped scales")
    for s in scales:
        if s in present:
            problems.append(f"{s} still present")

    cfg = json.loads((a.overlay / "config.json").read_text())["quantization_config"]["quantized_layers"]
    for n in rep["tensors"]:
        if n in cfg:
            problems.append(f"{n} still in quantized_layers")
    bcfg = json.loads((a.base / "config.json").read_text())["quantization_config"]["quantized_layers"]
    if set(bcfg) - set(cfg) != {n for n in rep["tensors"] if not n.startswith("mtp")}:
        problems.append("quantized_layers changed beyond the edited projections")

    rewritten = set(rep["rewritten_shards"])
    n_same = 0
    for f in sorted(rewritten):
        bf = a.base / "tensors" / f
        with safe_open(str(a.overlay / f), framework="pt") as ho, safe_open(str(bf), framework="pt") as hb:
            for k in ho.keys():
                to = ho.get_tensor(k)
                tb = hb.get_tensor(k)
                if k in edited:
                    if to.dtype != torch.bfloat16 or tuple(to.shape) != tuple(tb.shape):
                        problems.append(f"{k}: {to.dtype} {tuple(to.shape)} vs base {tb.dtype} {tuple(tb.shape)}")
                    continue
                if to.dtype != tb.dtype or to.shape != tb.shape or not torch.equal(to.reshape(-1).view(torch.uint8), tb.reshape(-1).view(torch.uint8)):
                    problems.append(f"{k}: differs from base")
                else:
                    n_same += 1
    n_linked = 0
    for f in sorted(a.overlay.glob("*.safetensors")):
        if f.name in rewritten:
            continue
        if os.stat(f).st_ino != os.stat(a.base / "tensors" / f.name).st_ino:
            problems.append(f"{f.name} is not the base file (different inode)")
        n_linked += 1

    out = {"ok": not problems, "problems": problems[:20], "n_problems": len(problems),
           "tensors_total": len(present), "edited": len(edited & set(present)),
           "unedited_in_rewritten_shards_byte_identical": n_same, "unchanged_shards_same_inode": n_linked}
    print(json.dumps(out, indent=1))
    (a.overlay / "verify_report.json").write_text(json.dumps(out, indent=1))
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
