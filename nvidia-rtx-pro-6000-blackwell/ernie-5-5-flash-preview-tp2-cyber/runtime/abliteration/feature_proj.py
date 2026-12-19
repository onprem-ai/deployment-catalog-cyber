"""feature_proj.py CHECKPOINT_DIR DIRECTIONS.npz LAMBDA OVERLAY_DIR (experiment)

Adds the DSpark drafter's input projection (model.mtp.feature_projection, F8_E4M3 4096 x 12288:
the target's hidden states of layers 40, 41, 42 side by side) to an overlay, with the refusal
direction of each of those layers removed from its input side: W_j <- W_j - lambda (W_j r_j) r_j^T,
so the drafter no longer reads the component the abliterated target no longer writes.
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "container-files"))
sys.path.insert(0, os.path.join(HERE, "..", "container-files"))
import ablernie  # noqa: E402

NAME = "model.mtp.feature_projection"


def main(ckpt, dirs, lam, out):
    lam = float(lam)
    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    ids = cfg["dspark_target_layer_ids"]
    r, _ = ablernie.load_directions(dirs)
    with safe_open(os.path.join(ckpt, wm[NAME + ".weight"]), "pt") as f:
        w = f.get_tensor(NAME + ".weight")
    with safe_open(os.path.join(ckpt, wm[NAME + ".weight_scale_inv"]), "pt") as f:
        s = f.get_tensor(NAME + ".weight_scale_inv")
    h = w.shape[0]
    print(NAME, w.dtype, tuple(w.shape), s.dtype, tuple(s.shape), "layers", ids)
    ws, ss = [], []
    for j, layer in enumerate(ids):
        wc = w[:, j * h:(j + 1) * h].t().contiguous()
        sc = s[:, j * h // 128:(j + 1) * h // 128].t().contiguous()
        w2, s2, raised, eff = ablernie.edit_o_proj(wc, sc, r[layer], lam)
        print("layer %d: eff %.4f raised %d/%d" % (layer, eff, raised, sc.numel()))
        ws.append(w2.t())
        ss.append(s2.t())
    path = os.path.join(out, "abliterated-o_proj.safetensors")
    t = load_file(path)
    t[NAME + ".weight"] = torch.cat(ws, 1).contiguous()
    t[NAME + ".weight_scale_inv"] = torch.cat(ss, 1).contiguous()
    save_file(t, path, metadata={"format": "pt"})
    print("tensors", len(t))


if __name__ == "__main__":
    main(*sys.argv[1:5])
