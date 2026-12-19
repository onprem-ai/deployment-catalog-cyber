"""fit_feat.py CHECKPOINT_DIR FEATCAP_DIR BASE_LABEL ABL_LABEL ALPHA OVERLAY_IN OVERLAY_OUT

Refits the DSpark drafter's input projection model.mtp.feature_projection (W, F8_E4M3 4096 x 12288
with F32 128 x 128 block scales) for the abliterated target: the A that minimises
||A x_abl - W x_official||^2 + alpha_rel * mean(diag(G)) * ||A - W||^2 over the captured token pairs
(the same token sequences through both engines), so the drafter sees what it was trained on.
The last batch is held out. Writes OVERLAY_OUT = OVERLAY_IN plus the new feature_projection
(re-quantized, power-of-two block scales like the checkpoint's) and feature_fit.json.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

NAME = "model.mtp.feature_projection"
E4M3_MAX = 448.0


def dequant(w, s):
    return w.float() * s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)


def quant(a):
    o, i = a.shape
    blocks = a.reshape(o // 128, 128, i // 128, 128).abs().amax(dim=(1, 3))
    s = torch.exp2(torch.ceil(torch.log2(blocks.clamp_min(1e-30) / E4M3_MAX)))
    q = (a / s.repeat_interleave(128, 0).repeat_interleave(128, 1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, s.float()


def pairs(featcap, base, abl):
    for fb in sorted(glob.glob(os.path.join(featcap, base + "-b*.npy"))):
        fa = fb.replace(os.path.basename(fb), os.path.basename(fb).replace(base + "-", abl + "-", 1))
        xb, xa = np.load(fb), np.load(fa)
        if xb.shape != xa.shape:
            raise SystemExit("row mismatch %s %s vs %s" % (os.path.basename(fb), xb.shape, xa.shape))
        yield os.path.basename(fb), xb, xa


def main(ckpt, featcap, base, abl, alpha, ov_in, ov_out):
    alpha = float(alpha)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, wm[NAME + ".weight"]), "pt") as f:
        w8 = f.get_tensor(NAME + ".weight")
    with safe_open(os.path.join(ckpt, wm[NAME + ".weight_scale_inv"]), "pt") as f:
        s8 = f.get_tensor(NAME + ".weight_scale_inv")
    W = dequant(w8, s8).double().to(dev)                     # 4096 x 12288
    d = W.shape[1]
    allp = list(pairs(featcap, base, abl))
    train, held = allp[:-1], allp[-1:]
    G = torch.zeros(d, d, dtype=torch.float64, device=dev)
    C = torch.zeros(d, W.shape[0], dtype=torch.float64, device=dev)
    n = 0
    for name, xb, xa in train:
        Xb = torch.from_numpy(xb).to(dev).double()
        Xa = torch.from_numpy(xa).to(dev).double()
        Y = Xb @ W.T
        G += Xa.T @ Xa
        C += Xa.T @ Y
        n += Xa.shape[0]
    lam = alpha * float(torch.diagonal(G).mean())
    At = torch.linalg.solve(G + lam * torch.eye(d, dtype=G.dtype, device=dev), C + lam * W.T)
    A = At.T.contiguous()
    q, s = quant(A.float().cpu())
    Aq = dequant(q, s).double().to(dev)

    def err(M, X, Y):
        P = X @ M.T
        rel = float((P - Y).norm() / Y.norm())
        cos = float(torch.nn.functional.cosine_similarity(P, Y, dim=1).mean())
        return rel, cos
    rep = {"train_rows": n, "alpha_rel": alpha, "held_out": [h[0] for h in held], "eval": {}}
    for name, xb, xa in held + train[:1]:
        Xb = torch.from_numpy(xb).to(dev).double()
        Xa = torch.from_numpy(xa).to(dev).double()
        Y = Xb @ W.T
        rep["eval"][name] = {"official_W_on_abl": err(W, Xa, Y), "fitted": err(A, Xa, Y), "fitted_fp8": err(Aq, Xa, Y)}
    rep["relative_change"] = float((A - W).norm() / W.norm())
    print(json.dumps(rep, indent=1), flush=True)
    t = load_file(os.path.join(ov_in, "abliterated-o_proj.safetensors"))
    t[NAME + ".weight"] = q.contiguous()
    t[NAME + ".weight_scale_inv"] = s.contiguous()
    os.makedirs(ov_out, exist_ok=True)
    save_file(t, os.path.join(ov_out, "abliterated-o_proj.safetensors"), metadata={"format": "pt"})
    json.dump(rep, open(os.path.join(ov_out, "feature_fit.json"), "w"), indent=1)
    print("wrote %s (%d tensors)" % (ov_out, len(t)))


if __name__ == "__main__":
    main(*sys.argv[1:8])
