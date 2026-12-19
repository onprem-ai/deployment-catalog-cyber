"""build_overlay.py CHECKPOINT_DIR DIRECTIONS.npz LAMBDA OUT_DIR

Builds the overlay from RadixArk/Qwen4-35B-A3B-NVFP4 at 7d83fac3c8f038eebf69d6373e332853fb5001a7:
the attention output projections (BF16 2048 x 4096; the checkpoint quantizes only the experts and
the PLE table) of the 40 layers (30 linear_attn.out_proj, 10 self_attn.o_proj) and of the MTP
layer (mtp.layers.0.self_attn.o_proj, which gets r_draft), edited as W <- W - lambda r (r^T W) in
float64 and rounded to BF16 (container-files/ablqwen4.edit_proj), in one safetensors file with the
checkpoint's names, dtypes and shapes. Writes abliteration_report.json (per projection: source
and result SHA-256, effective lambda, changed elements, relative edit size).
"""
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "container-files"))  # the card's layout
sys.path.insert(0, os.path.join(HERE, "..", "container-files"))        # a copy of both folders side by side
sys.path.insert(0, "/opt/profile-files")
import ablqwen4  # noqa: E402

REPO, REV = "RadixArk/Qwen4-35B-A3B-NVFP4", "7d83fac3c8f038eebf69d6373e332853fb5001a7"


def main(ckpt, dirs_path, lam, out):
    lam = float(lam)
    os.makedirs(out, exist_ok=True)
    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    names = [k for k in wm if ablqwen4._CKPT.match(k)]
    names.sort(key=lambda k: (k.startswith("mtp."), int(re.search(r"layers\.(\d+)\.", k).group(1))))
    r, rd = ablqwen4.load_directions(dirs_path)
    tensors = {}
    report = {"base": REPO, "revision": REV, "lambda": lam,
              "directions_sha256": hashlib.sha256(open(dirs_path, "rb").read()).hexdigest(), "tensors": {}}
    for name in names:
        m = ablqwen4._CKPT.match(name)
        direction = rd if m["kind"] == "mtp" else r[int(m["idx"])]
        with safe_open(os.path.join(ckpt, wm[name]), "pt") as f:
            w = f.get_tensor(name)
        t0 = time.time()
        w2, eff = ablqwen4.edit_proj(w, direction, lam)
        rel = float((w2.double() - w.double()).norm() / w.double().norm())
        changed = float((w2.view(torch.int16) != w.view(torch.int16)).float().mean())
        tensors[name] = w2
        report["tensors"][name] = {"source_shard": wm[name], "dtype": str(w.dtype), "shape": list(w.shape),
                                   "effective_lambda": round(eff, 5), "changed_elements": round(changed, 5),
                                   "relative_edit": round(rel, 5), "sha256_source": ablqwen4.tensor_sha256(w),
                                   "sha256": ablqwen4.tensor_sha256(w2)}
        print("%-55s eff %.4f changed %.3f rel %.4f %.1fs" % (name, eff, changed, rel, time.time() - t0), flush=True)
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        t = tensors[k]
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    header["__metadata__"] = {"format": "pt"}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    fn = os.path.join(out, "abliterated-o_proj.safetensors")
    with open(fn, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    report["file"] = {"name": os.path.basename(fn), "bytes": os.path.getsize(fn), "sha256": h.hexdigest(), "tensors": len(tensors)}
    effs = [v["effective_lambda"] for v in report["tensors"].values()]
    rels = [v["relative_edit"] for v in report["tensors"].values()]
    report["summary"] = {"projections": len(effs), "effective_lambda_median": float(np.median(effs)),
                         "effective_lambda_min": min(effs), "effective_lambda_max": max(effs),
                         "relative_edit_median": float(np.median(rels)), "relative_edit_max": max(rels)}
    json.dump(report, open(os.path.join(out, "abliteration_report.json"), "w"), indent=1)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
