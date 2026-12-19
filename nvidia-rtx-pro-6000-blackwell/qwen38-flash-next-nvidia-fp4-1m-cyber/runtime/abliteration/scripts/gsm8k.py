"""GSM8K capability check: fixed subset, greedy, thinking mode. Base vs abliterated.

Run inside the container: python3 /scripts/gsm8k.py --label base [--lam 0]
Not comparable to the 97.3% sgl-eval number in the RadixArk notes (different
harness, subset, greedy); it is a paired before/after check on identical questions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/scripts")
import common  # noqa: E402
from probe import set_lam  # noqa: E402

OUT = Path("/out")
PROMPT = ("Solve the following math problem. Put your final answer as a plain number "
          "on the last line in the form 'Answer: <number>'.\n\n{q}")


def num(s):
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def extract(text):
    m = re.findall(r"Answer:\s*\**\s*(-?[\d,]*\.?\d+)", text or "")
    if m:
        return num(m[-1])
    m = re.findall(r"\\boxed\{\s*(-?[\d,]*\.?\d+)", text or "")
    if m:
        return num(m[-1])
    m = re.findall(r"-?[\d,]*\.?\d+", text or "")
    return num(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    common.wait_health()
    if args.lam is not None:
        set_lam(args.lam)
    rows = [json.loads(line) for line in (common.CORPUS / "gsm8k_test.jsonl").read_text().splitlines()]
    rows = rows[: args.n]  # first n, fixed order: identical questions for every run

    def one(row):
        gold = num(row["answer"].split("####")[-1])
        try:
            r = common.chat(PROMPT.format(q=row["question"]), "think", args.max_tokens)
        except Exception as e:
            r = {"answer": "", "finish_reason": None, "error": str(e)}
        pred = extract(r["answer"])
        return {"q": row["question"], "gold": gold, "pred": pred,
                "correct": pred is not None and gold is not None and abs(pred - gold) < 1e-6,
                "finish_reason": r.get("finish_reason"), "answer_tail": r["answer"][-300:],
                "completion_tokens": r.get("usage", {}).get("completion_tokens")}

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        rs = list(ex.map(one, rows))
    n = len(rs)
    rep = {"label": args.label, "lam": args.lam, "n": n,
           "accuracy": sum(r["correct"] for r in rs) / n,
           "truncated_rate": sum(r["finish_reason"] == "length" for r in rs) / n,
           "no_answer_rate": sum(r["pred"] is None for r in rs) / n,
           "mean_completion_tokens": sum((r["completion_tokens"] or 0) for r in rs) / n,
           "seconds": round(time.time() - t0)}
    d = OUT / "gsm8k"
    d.mkdir(exist_ok=True)
    (d / f"{args.label}.detail.json").write_text(json.dumps(rs, indent=1))
    (d / f"{args.label}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
