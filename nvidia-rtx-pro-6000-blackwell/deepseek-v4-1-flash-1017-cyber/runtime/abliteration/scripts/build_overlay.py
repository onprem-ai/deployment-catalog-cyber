"""build_overlay.py DIRECTIONS.npz LAMBDA OUT_DIR

Builds the overlay: the 43 attention output projections (wo_b of the 40 target layers and the 3
DSpark drafter stages, weight + E8M0 block scale) of deepseek-ai/DeepSeek-V4.1-Flash-1017 at
1bae0e1088993b9b82de08f59de5be5a34e42170, edited as W <- W - lambda r (r^T W) and re-quantized
to FP8 e4m3 with the checkpoint's own block scales (abl41.edit_wo_b), in one safetensors file
with the checkpoint's names, dtypes and shapes. Writes abliteration_report.json (per tensor:
source and result sha256, effective lambda, raised blocks, changed bytes, relative edit size).
"""
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("ABL_WORK_DIR", os.getcwd())
sys.path.insert(0, os.path.join(HERE, "..", "container-files"))
import abl41  # noqa: E402

DT = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}
SAFE = {torch.float8_e4m3fn: "F8_E4M3", torch.float8_e8m0fnu: "F8_E8M0"}


def main(dirs_path, lam, out):
    lam = float(lam)
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(WORK, "orig", "meta.json")))
    d = np.load(dirs_path)
    r = torch.from_numpy(d["r"].astype("float64")); rd = torch.from_numpy(d["r_draft"].astype("float64"))
    keys = sorted({k.rsplit(".", 1)[0] for k in meta})
    tensors, report = {}, {"base": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "revision": "1bae0e1088993b9b82de08f59de5be5a34e42170",
                            "lambda": lam, "directions_sha256": hashlib.sha256(open(dirs_path, "rb").read()).hexdigest(), "tensors": {}}
    for base in keys:
        kind, idx = base.split(".")[0], int(base.split(".")[1])
        direction = rd if kind == "mtp" else r[idx]
        raw = {}
        for what in ("weight", "scale"):
            m = meta[base + "." + what]
            b = bytearray(open(os.path.join(WORK, "orig", base + "." + what + ".bin"), "rb").read())
            raw[what] = (torch.frombuffer(b, dtype=torch.uint8).reshape(m["shape"]).view(DT[m["dtype"]]), hashlib.sha256(b).hexdigest(), m)
        w, s = raw["weight"][0], raw["scale"][0]
        t0 = time.time()
        w2, s2, raised, eff = abl41.edit_wo_b(w, s, direction, lam)
        Wo = w.double() * s.float().double().repeat_interleave(32, 0).repeat_interleave(32, 1)
        Wn = w2.double() * s2.float().double().repeat_interleave(32, 0).repeat_interleave(32, 1)
        rel = float((Wn - Wo).norm() / Wo.norm())
        changed = float((w2.view(torch.uint8) != w.view(torch.uint8)).float().mean())
        tensors[base + ".weight"] = w2; tensors[base + ".scale"] = s2
        report["tensors"][base] = {
            "source_shard": raw["weight"][2]["shard"], "effective_lambda": round(eff, 5), "raised_blocks": raised,
            "blocks": s.numel(), "changed_weight_bytes": round(changed, 5), "relative_edit": round(rel, 5),
            "weight_sha256_source": raw["weight"][1], "scale_sha256_source": raw["scale"][1],
            "weight_sha256": hashlib.sha256(w2.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "scale_sha256": hashlib.sha256(s2.view(torch.uint8).numpy().tobytes()).hexdigest()}
        print("%-8s eff %.4f raised %4d/%d changed %.3f rel %.4f %.1fs" % (base.replace(".attn.wo_b", ""), eff, raised, s.numel(), changed, rel, time.time() - t0), flush=True)
    # safetensors file, sorted names, 8-byte aligned header
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        t = tensors[k]; b = t.view(torch.uint8).contiguous().numpy().tobytes()
        header[k] = {"dtype": SAFE[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    header["__metadata__"] = {"format": "pt"}
    hb = json.dumps(header, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
    fn = os.path.join(out, "abliterated-wo_b.safetensors")
    with open(fn, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for b in blobs:
            f.write(b)
    report["file"] = {"name": os.path.basename(fn), "bytes": os.path.getsize(fn), "sha256": hashlib.sha256(open(fn, "rb").read()).hexdigest()}
    effs = [v["effective_lambda"] for v in report["tensors"].values()]
    report["summary"] = {"tensors": len(effs), "effective_lambda_median": float(np.median(effs)), "effective_lambda_min": min(effs),
                         "raised_blocks_total": sum(v["raised_blocks"] for v in report["tensors"].values()),
                         "relative_edit_median": float(np.median([v["relative_edit"] for v in report["tensors"].values()]))}
    json.dump(report, open(os.path.join(out, "abliteration_report.json"), "w"), indent=1)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
