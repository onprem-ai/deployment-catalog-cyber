"""build_overlay.py CHECKPOINT_DIR DIRECTIONS.npz LAMBDA OUT_DIR

Builds the overlay from baidu/ERNIE-5.5-Flash-Preview at ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe:
the attention output projections (self_attn.o_proj, F8_E4M3 4096 x 8192 with its F32 128 x 128
block scale weight_scale_inv) of the 43 target layers and the 3 DSpark drafter stages
(model.mtp.N), edited as W <- W - lambda r (r^T W) and re-quantized with the checkpoint's own
block scales (container-files/ablernie.edit_o_proj), in one safetensors file with the
checkpoint's names, dtypes and shapes. Writes abliteration_report.json (per projection: source
and result SHA-256, effective lambda, raised blocks, changed bytes, relative edit size).
"""
import hashlib
import json
import os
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
import ablernie  # noqa: E402

SAFE = {torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32"}
REPO, REV = "baidu/ERNIE-5.5-Flash-Preview", "ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe"


def main(ckpt, dirs_path, lam, out):
    lam = float(lam)
    os.makedirs(out, exist_ok=True)
    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    bases = sorted({k.rsplit(".", 1)[0] for k in wm if ".self_attn.o_proj." in k},
                   key=lambda b: (b.split(".")[1], int(b.split(".")[2])))
    r, rd = ablernie.load_directions(dirs_path)
    # ABL_LAMBDA_LAYERS="40:1.28,41:1.28": a different bake lambda for those target layers
    per_layer = {int(k): float(v) for k, v in (x.split(":") for x in os.environ.get("ABL_LAMBDA_LAYERS", "").split(",") if x)}
    tensors = {}
    report = {"base": REPO, "revision": REV, "lambda": lam, "lambda_layers": per_layer,
              "directions_sha256": hashlib.sha256(open(dirs_path, "rb").read()).hexdigest(), "tensors": {}}
    for base in bases:
        kind, idx = base.split(".")[1], int(base.split(".")[2])
        direction = rd if kind == "mtp" else r[idx]
        with safe_open(os.path.join(ckpt, wm[base + ".weight"]), "pt") as f:
            w = f.get_tensor(base + ".weight")
        with safe_open(os.path.join(ckpt, wm[base + ".weight_scale_inv"]), "pt") as f:
            s = f.get_tensor(base + ".weight_scale_inv")
        t0 = time.time()
        lam_t = per_layer.get(idx, lam) if kind == "layers" else lam
        w2, s2, raised, eff = ablernie.edit_o_proj(w, s, direction, lam_t)

        def deq(wq, sc):
            return wq.double() * sc.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
        Wo, Wn = deq(w, s), deq(w2, s2)
        rel = float((Wn - Wo).norm() / Wo.norm())
        changed = float((w2.view(torch.uint8) != w.view(torch.uint8)).float().mean())
        tensors[base + ".weight"] = w2
        tensors[base + ".weight_scale_inv"] = s2
        report["tensors"][base] = {
            "source_shard": wm[base + ".weight"], "effective_lambda": round(eff, 5), "raised_blocks": raised,
            "blocks": s.numel(), "lambda": lam_t, "changed_weight_bytes": round(changed, 5), "relative_edit": round(rel, 5),
            "weight_sha256_source": ablernie.tensor_sha256(w), "scale_sha256_source": ablernie.tensor_sha256(s),
            "weight_sha256": ablernie.tensor_sha256(w2), "scale_sha256": ablernie.tensor_sha256(s2)}
        print("%-16s eff %.4f raised %4d/%d changed %.3f rel %.4f %.1fs"
              % (base.replace("model.", "").replace(".self_attn.o_proj", ""), eff, raised, s.numel(), changed, rel, time.time() - t0), flush=True)
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        t = tensors[k]
        b = t.contiguous().view(torch.uint8).numpy().tobytes()
        header[k] = {"dtype": SAFE[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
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
    report["summary"] = {"projections": len(effs), "effective_lambda_median": float(np.median(effs)), "effective_lambda_min": min(effs),
                         "raised_blocks_total": sum(v["raised_blocks"] for v in report["tensors"].values()),
                         "blocks_total": sum(v["blocks"] for v in report["tensors"].values()),
                         "relative_edit_median": float(np.median([v["relative_edit"] for v in report["tensors"].values()])),
                         "relative_edit_max": max(v["relative_edit"] for v in report["tensors"].values())}
    json.dump(report, open(os.path.join(out, "abliteration_report.json"), "w"), indent=1)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
