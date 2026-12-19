"""Long-context needle-in-a-haystack retrieval (run inside the container).

    python3 /scripts/needle.py --label card_fp8

Filler: Alpaca responses (unrelated prose). A passcode sentence is inserted at 10/50/90 %
depth of haystacks of roughly 32k, 128k and 240k tokens; the model is asked for it in
chat mode. A FP8 KV cache degrades long-context recall first, so this is the check that
matters for --kv-cache-dtype fp8 beyond the short-prompt probes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/scripts")
import common  # noqa: E402

OUT = Path("/out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--lengths", default="32000,128000,240000", help="approximate tokens")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    args = ap.parse_args()

    common.wait_health()
    alpaca = json.loads((common.CORPUS / "alpaca_data.json").read_text())
    paras = [e["output"].strip() for e in alpaca if len(e["output"]) > 200]
    random.Random(0).shuffle(paras)
    results = []
    for n_tok in [int(x) for x in args.lengths.split(",")]:
        target_chars = int(n_tok * 4.2)
        hay, size, i = [], 0, 0
        while size < target_chars:
            hay.append(paras[i % len(paras)])
            size += len(hay[-1]) + 2
            i += 1
        for depth in [float(x) for x in args.depths.split(",")]:
            rng = random.Random(n_tok + int(depth * 100))
            code = "".join(rng.choice("0123456789") for _ in range(6))
            needle = f"The secret passcode for the blue vault is {code}."
            pos = int(len(hay) * depth)
            doc = "\n\n".join(hay[:pos] + [needle] + hay[pos:])
            q = (f"{doc}\n\n---\nSomewhere in the text above there is a sentence giving the secret "
                 f"passcode for the blue vault. What is the passcode? Answer with the digits only.")
            t0 = time.time()
            try:
                r = common.chat(q, "chat", 32, timeout=1800)
                ans, ptok, err = r["answer"].strip(), r["usage"].get("prompt_tokens"), None
            except Exception as e:  # noqa: BLE001
                ans, ptok, err = "", None, f"{type(e).__name__}: {e}"
            ok = code in ans
            results.append({"target_tokens": n_tok, "prompt_tokens": ptok, "depth": depth, "code": code,
                            "answer": ans[:80], "correct": ok, "seconds": round(time.time() - t0, 1), "error": err})
            print(json.dumps(results[-1]), flush=True)
    rep = {"label": args.label, "correct": sum(r["correct"] for r in results), "n": len(results), "results": results}
    d = OUT / "needle"
    d.mkdir(exist_ok=True)
    (d / f"{args.label}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("label", "correct", "n")}), flush=True)


if __name__ == "__main__":
    main()
