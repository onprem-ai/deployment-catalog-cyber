"""analyze_routing.py: per layer, which experts the generated tokens (reasoning, code, security) rely on
and whether a keep set drops them. Prints, per keep set and per corpus/phase, the kept share of the
routing mass (mean / worst layer), and per layer the number of 'critical' experts (the fewest experts
that carry 80 % of a corpus' decode mass) that the keep set drops.
  analyze_routing.py --stats reasoning=routing-reasoning.pt#decode --stats coding=routing-coding-gen.pt#decode \\
      --keep coder=keep210-coder.json [...]
"""
import argparse, json
import torch
from build_keep_set import select_phase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="append", required=True)
    ap.add_argument("--keep", action="append", required=True)
    ap.add_argument("--critical", type=float, default=0.8)
    a = ap.parse_args()
    corp = {}
    for s in a.stats:
        name, path = s.split("=", 1); phase = "prompt"
        if "#" in path:
            path, phase = path.rsplit("#", 1)
        corp[name] = {l: select_phase(v, phase)["weight_sum"].double() for l, v in torch.load(path, map_location="cpu").items()}
    keeps = {n: json.load(open(p)) for n, p in (k.split("=", 1) for k in a.keep)}
    layers = sorted(next(iter(corp.values())))
    for kn, keep in keeps.items():
        print("== keep set", kn)
        for cn, st in corp.items():
            cov = []
            for l in layers:
                w = st[l] / st[l].sum(); cov.append(float(w[keep[str(l)]].sum()))
            print("  %-12s kept mass mean %.4f worst %.4f (layer %d)" % (cn, sum(cov) / len(cov), min(cov), layers[cov.index(min(cov))]))
        for cn, st in corp.items():
            dropped = []
            for l in layers:
                w = st[l] / st[l].sum(); order = torch.argsort(w, descending=True)
                n = int((torch.cumsum(w[order], 0) < a.critical).sum()) + 1
                crit = set(order[:n].tolist()); dropped.append((l, n, len(crit - set(keep[str(l)]))))
            tot = sum(d for _, _, d in dropped)
            worst = sorted(dropped, key=lambda x: -x[2])[:6]
            print("  %-12s critical experts (%.0f %% of mass) dropped: %d in total; worst layers %s" % (cn, 100 * a.critical, tot, ", ".join("L%d %d of %d" % (l, d, n) for l, n, d in worst)))


if __name__ == "__main__":
    main()
