"""build_overlay.py CAND.npz LAMBDA OUT: the edited attention outputs (attention.wo) of the 40 layers and the MTP layer.
W <- W - lambda r (r^T W) in float64, stored BF16 under the checkpoint's names. The 9 sparse-attention tensors have a
qscale_weight (1 x 32 blocks) and become FP8 in the engine: a block's scale is raised only where the edit overflows E4M3."""
import hashlib, json, os, struct, sys
import numpy as np, torch
from safetensors import safe_open
cand, lam, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; C = "/models/model/"; os.makedirs(out, exist_ok=True)
wm = json.load(open(C + "consolidated.safetensors.index.json"))["weight_map"]
def g(k):
    with safe_open(C + wm[k], "pt") as f: return f.get_tensor(k)
R = np.load(cand)["R"].astype(np.float64); assert R.shape == (40, 1, 3072)
names = sorted([k[:-7] for k in wm if k.startswith("layers.") and k.endswith(".attention.wo.weight")], key=lambda x: int(x.split(".")[1]))
assert len(names) == 40
jobs = [(n, i) for i, n in enumerate(names)] + [("mtp_layers.0.attention.wo", 39)]
ex = lambda s, w: s.double().repeat_interleave(w.shape[0] // s.shape[0], 0).repeat_interleave(w.shape[1] // s.shape[1], 1)
fp8 = lambda w, S: (w / S).float().clamp(-448, 448).to(torch.float8_e4m3fn).double() * S
sha = lambda b: hashlib.sha256(b).hexdigest(); raw = lambda t: t.contiguous().view(torch.uint8).numpy().tobytes()
T, rep = {}, {}
for n, i in jobs:
    w = g(n + ".weight"); assert w.dtype == torch.bfloat16; r = torch.from_numpy(R[i, 0]); r = r / r.norm(); W = w.double(); rW = r @ W
    new = (W - lam * torch.outer(r, rW)).to(torch.bfloat16); T[n + ".weight"] = new; raised = blocks = 0; Wo, Wn = W, new.double()
    if n + ".qscale_weight" in wm:
        s = g(n + ".qscale_weight"); S = ex(s, w); a, b = s.shape
        bm = (new.double() / S).abs().reshape(a, w.shape[0] // a, b, w.shape[1] // b).amax((1, 3)); over = bm > 448; s2 = s.clone()
        s2[over] = (s.double()[over] * torch.pow(2.0, torch.ceil(torch.log2(bm[over] / 448)))).float()
        raised, blocks = int(over.sum()), s.numel(); T[n + ".qscale_weight"] = s2; Wo, Wn = fp8(W, S), fp8(new.double(), ex(s2, w))
    a0 = r @ Wo; eff = 1 - float((r @ Wn) @ a0) / float(a0 @ a0)
    rep[n] = {"direction_layer": i, "effective_lambda": round(eff, 4), "raised_blocks": raised, "blocks": blocks, "relative_edit": round(float((Wn - Wo).norm() / Wo.norm()), 4), "source_sha256": sha(raw(w)), "sha256": sha(raw(new))}
h, off, B = {"__metadata__": {"format": "pt"}}, 0, []
for k in sorted(T):
    b = raw(T[k]); h[k] = {"dtype": {torch.bfloat16: "BF16", torch.float32: "F32"}[T[k].dtype], "shape": list(T[k].shape), "data_offsets": [off, off + len(b)]}; off += len(b); B.append(b)
hb = json.dumps(h, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8); p = out + "/abliterated-wo.safetensors"
open(p, "wb").write(struct.pack("<Q", len(hb)) + hb + b"".join(B))
E = [v["effective_lambda"] for v in rep.values()]; Q = [v["relative_edit"] for v in rep.values()]
S = {"tensors": len(T), "MB": round(os.path.getsize(p) / 1e6), "sha256": sha(open(p, "rb").read()), "lambda": lam, "effective_median": float(np.median(E)), "effective_min": min(E), "effective_max": max(E),
     "raised": sum(v["raised_blocks"] for v in rep.values()), "blocks": sum(v["blocks"] for v in rep.values()), "relative_edit_median": float(np.median(Q)), "relative_edit_max": max(Q), "largest": max(rep, key=lambda n: rep[n]["relative_edit"])}
json.dump({"base": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "revision": "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07", "directions_sha256": sha(open(cand, "rb").read()), "summary": S, "tensors": rep}, open(out + "/abliteration_report.json", "w"), indent=1); print(json.dumps(S))
