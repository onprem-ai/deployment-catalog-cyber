"""build_keep_set.py: a per-layer expert keep set from routing statistics of several corpora.

  build_keep_set.py --keep 210 --stats coding=routing-coding.pt:1 --out keep210-coder.json

Each --stats NAME=FILE[#PHASE]:WEIGHT is a rank's routing-<suite>.pt written by abl41.py (ABL_ROUTING=1):
{layer: {counts, weight_sum, weight_sq, weight_max, "decode": {...}}}; PHASE is prompt (the top-level
counts, the default), decode (the generated tokens) or all (both summed). Per layer and corpus the criterion (weight_sum,
the gate-weight mass an expert carries) is normalized to sum 1. Per layer the script solves a 0/1
program (HiGHS): exactly KEEP experts, maximizing the WEIGHT-weighted mass of the corpora, subject to
every --floor NAME=ALPHA: the kept mass of that corpus >= ALPHA x the best mass any KEEP experts can
carry for it. A floor that cannot be met is lowered in steps of 0.005 for that layer and reported.
Writes {"<layer>": [expert ids]} (the keep-set format expert_keep.py reads; no drafter entries, so the
drafter keeps all its experts) and prints per-corpus coverage (worst layer / mean).
"""
import argparse, json
import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp


def select_phase(v, phase):
    keys = ("counts", "weight_sum", "weight_sq", "weight_max")
    prompt = {k: v[k] for k in keys}
    if phase == "prompt":
        return prompt
    dec = v.get("decode")
    if dec is None:
        raise SystemExit("phase %s asked, but the statistics hold prompt tokens only" % phase)
    if phase == "decode":
        return dec
    return {k: (torch.maximum(prompt[k], dec[k]) if k == "weight_max" else prompt[k] + dec[k]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--stats", action="append", required=True, help="NAME=FILE:WEIGHT")
    ap.add_argument("--floor", action="append", default=[], help="NAME=ALPHA")
    ap.add_argument("--criterion", default="weight_sum")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corp, weight = {}, {}
    for s in a.stats:
        name, rest = s.split("=", 1); path, w = rest.rsplit(":", 1)
        phase = "prompt"
        if "#" in path:
            path, phase = path.rsplit("#", 1)
        raw = torch.load(path, map_location="cpu")
        corp[name] = {l: select_phase(v, phase) for l, v in raw.items()}; weight[name] = float(w)
    floors = {k: float(v) for k, v in (f.split("=", 1) for f in a.floor)}
    layers = sorted(set.intersection(*(set(c) for c in corp.values())))
    keep, cov, lowered = {}, {n: [] for n in corp}, []
    for layer in layers:
        mass = {}
        for n, c in corp.items():
            t = c[layer][a.criterion].double().numpy()
            if t.sum() <= 0:
                raise SystemExit("corpus %s layer %s: no routing recorded" % (n, layer))
            mass[n] = t / t.sum()
        e = len(next(iter(mass.values())))
        best = {n: float(np.sort(m)[::-1][: a.keep].sum()) for n, m in mass.items()}
        obj = -sum(weight[n] * mass[n] for n in mass)
        alpha = dict(floors)
        while True:
            cons = [LinearConstraint(np.ones((1, e)), a.keep, a.keep)]
            for n, al in alpha.items():
                cons.append(LinearConstraint(mass[n][None, :], al * best[n], np.inf))
            r = milp(obj, constraints=cons, integrality=np.ones(e), bounds=Bounds(0, 1))
            if r.success:
                break
            alpha = {n: max(0.0, al - 0.005) for n, al in alpha.items()}
            lowered.append((layer, dict(alpha)))
        sel = sorted(int(i) for i in np.flatnonzero(r.x > 0.5))
        assert len(sel) == a.keep, (layer, len(sel))
        keep[str(layer)] = sel
        for n in mass:
            cov[n].append(float(mass[n][sel].sum()) / best[n])
    json.dump(keep, open(a.out, "w"), indent=1)
    print("wrote %s: %d layers, keep %d of %d" % (a.out, len(keep), a.keep, e))
    for n, v in cov.items():
        print("  %-14s kept mass / best possible: worst %.4f  mean %.4f" % (n, min(v), sum(v) / len(v)))
    for layer, al in lowered:
        print("  layer %s: floor lowered to %s" % (layer, al))


if __name__ == "__main__":
    main()
