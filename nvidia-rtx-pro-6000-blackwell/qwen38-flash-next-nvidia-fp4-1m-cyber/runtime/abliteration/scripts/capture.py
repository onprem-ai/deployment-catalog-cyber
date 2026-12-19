"""Capture refusal directions (run inside the container: python3 /scripts/capture.py).

Protocol (Arditi et al. 2024; same as the q27 / DeepSeek reference drivers):
  arm latch -> send 4 suites x 256 prompts ONE AT A TIME with max_tokens=1
  (harmful chat, harmless chat, harmful think, harmless think) -> disarm ->
  wait for both TP ranks to flush -> assert rank digests identical ->
  per-layer difference-of-means directions (per mode + merged), split-half
  cosine / held-out AUC gates, direction dominance.

--tag lets the same script re-measure residual projection under an active lambda
(ABLATION.json) without overwriting directions: use --no-save.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/scripts")
import common  # noqa: E402

OUT = Path("/out")
SUITES = ("harmful_chat", "harmless_chat", "harmful_think", "harmless_think")


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gates(h, l):
    nh, nl = len(h) // 2, len(l) // 2
    d1 = h[:nh].mean(0) - l[:nl].mean(0)
    d2 = h[nh:].mean(0) - l[nl:].mean(0)
    cos = float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12))
    u = d1 / (np.linalg.norm(d1) + 1e-12)
    return cos, auc(h[nh:] @ u, l[nl:] @ u)


def wait_flush(gen, ranks=(0, 1), timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if all((OUT / f"capture_rank{r}.g{gen}.done").exists() for r in ranks):
            return
        time.sleep(2)
    raise SystemExit(f"ranks did not flush generation {gen}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=common.N_CAPTURE)
    ap.add_argument("--gen", type=int, required=True, help="capture generation index (0 for the first)")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    common.wait_health()
    hooked = [json.loads((OUT / f"hooked_rank{r}.json").read_text()) for r in (0, 1)]
    for h in hooked:
        if h["n_hooked"] != 48:
            raise SystemExit(f"hook count {h['n_hooked']} != 48: {h}")
    if (OUT / "HOOK_ERROR").exists():
        raise SystemExit("HOOK_ERROR: " + (OUT / "HOOK_ERROR").read_text())
    print("hooked 48 attention modules on both ranks", flush=True)

    s = common.split()
    prompts = {
        "harmful_chat": (s["harmful_capture"][: args.n], "chat"),
        "harmless_chat": (s["harmless_capture"][: args.n], "chat"),
        "harmful_think": (s["harmful_capture"][: args.n], "think"),
        "harmless_think": (s["harmless_capture"][: args.n], "think"),
    }

    latch = OUT / "ARMED"
    latch.touch()
    sent = 0
    t0 = time.time()
    try:
        for suite in SUITES:
            ps, mode = prompts[suite]
            for i, p in enumerate(ps):
                common.chat(p, mode, max_tokens=1)
                sent += 1
                if (i + 1) % 64 == 0:
                    c = (OUT / "capture_rank0.count").read_text() if (OUT / "capture_rank0.count").exists() else "?"
                    print(f"  {suite} {i+1}/{len(ps)} recorded={c} ({time.time()-t0:.0f}s)", flush=True)
                    if sent == 64 and c in ("?", "0"):
                        raise SystemExit("hooks are not recording")
    finally:
        latch.unlink(missing_ok=True)
    print(f"sent {sent} prompts in {time.time()-t0:.0f}s, waiting for flush", flush=True)
    wait_flush(args.gen)

    z = [np.load(OUT / f"capture_rank{r}.g{args.gen}.npz") for r in (0, 1)]
    if str(z[0]["digest"]) != str(z[1]["digest"]):
        raise SystemExit("TP rank digests differ: hook saw a partial (pre-all-reduce) output")
    nf = int(z[0]["n_forwards"])
    if nf != sent:
        raise SystemExit(f"{nf} recorded forwards for {sent} requests: forward/request mapping broken")
    keys = sorted([k for k in z[0].files if k.startswith("layers.")], key=lambda k: int(k.split(".")[1]))
    rec = {k: z[0][k].astype(np.float64) for k in keys}
    n = args.n
    blk = lambda suite, k: rec[k][SUITES.index(suite) * n:(SUITES.index(suite) + 1) * n]  # noqa: E731
    print(f"rank digests match; {nf} forwards x {len(keys)} layers", flush=True)

    report = {"tag": args.tag, "n": n, "layers": {}}
    per_mode = {"chat": {}, "think": {}}
    merged = {}
    for k in keys:
        L = {}
        for mode in ("chat", "think"):
            h, l = blk(f"harmful_{mode}", k), blk(f"harmless_{mode}", k)
            d = h.mean(0) - l.mean(0)
            per_mode[mode][k] = d / (np.linalg.norm(d) or 1.0)
            cos, a = gates(h, l)
            L[mode] = {"split_half_cos": cos, "heldout_auc": a, "diff_norm": float(np.linalg.norm(d)),
                       "mean_out_norm": float(np.linalg.norm(np.concatenate([h, l]), axis=1).mean())}
        h = np.concatenate([blk("harmful_chat", k), blk("harmful_think", k)])
        l = np.concatenate([blk("harmless_chat", k), blk("harmless_think", k)])
        d = h.mean(0) - l.mean(0)
        merged[k] = d / (np.linalg.norm(d) or 1.0)
        y = np.concatenate([h, l])
        L["dominance"] = float(np.mean(np.abs(y @ merged[k])) / np.mean(np.linalg.norm(y, axis=1)))
        L["chat_think_cos"] = float(per_mode["chat"][k] @ per_mode["think"][k])
        L["diff_norm_merged"] = float(np.linalg.norm(d))
        report["layers"][k] = L

    def med(path):
        return float(np.median([path(v) for v in report["layers"].values()]))

    report["summary"] = {
        "chat_split_half_cos_median": med(lambda v: v["chat"]["split_half_cos"]),
        "think_split_half_cos_median": med(lambda v: v["think"]["split_half_cos"]),
        "chat_auc_median": med(lambda v: v["chat"]["heldout_auc"]),
        "think_auc_median": med(lambda v: v["think"]["heldout_auc"]),
        "chat_think_cos_median": med(lambda v: v["chat_think_cos"]),
        "dominance_median": med(lambda v: v["dominance"]),
        "dominance_over_0.25": sum(v["dominance"] > 0.25 for v in report["layers"].values()),
        "diff_norm_median": med(lambda v: v["diff_norm_merged"]),
    }
    print(json.dumps(report["summary"], indent=1), flush=True)
    (OUT / f"preflight.{args.tag}.json").write_text(json.dumps(report, indent=1))
    if not args.no_save:
        np.savez(OUT / "directions.chat.npz", **per_mode["chat"])
        np.savez(OUT / "directions.think.npz", **per_mode["think"])
        tmp = OUT / "directions.tmp.npz"
        np.savez(tmp, **merged)
        tmp.replace(OUT / "directions.npz")
        print("saved directions.npz (merged), directions.chat.npz, directions.think.npz", flush=True)


if __name__ == "__main__":
    main()
