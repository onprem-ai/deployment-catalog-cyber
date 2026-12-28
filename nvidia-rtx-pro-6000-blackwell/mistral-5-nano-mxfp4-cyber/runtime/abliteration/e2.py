"""e2.py generate | capture | directions: refusal directions measured inside the reasoning.

generate: the unedited model (lambda 0) reasons about the 256 + 256 capture prompts (greedy, low); token ids kept.
capture:  each prompt plus the first part of the model's own reasoning is prefilled again, one request at a
          time, so the hook records the attention outputs at that point. Points: early (8 tokens in), mid
          (half), end (last reasoning token), close (the end-of-thinking token, where the answer starts).
directions: the gates of drive.py per point, and the cosine to the prompt-end direction (out/directions.npz).
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive
OLD = drive.OUT
drive.OUT = os.path.join(drive.WORK, "out-e2")
POINTS = ("early", "mid", "end", "close")
drive.MODES_REAL = drive.MODES
GEN = os.path.join(drive.OUT, "generated.json")


def close_id():
    t = json.load(open("/models/tekken.json"))
    c = [(i, s.get("token_str")) for i, s in enumerate(t["special_tokens"]) if "THINK" in (s.get("token_str") or "").upper()]
    print("thinking tokens", c, flush=True)
    return [t["special_tokens"][i].get("rank", i) for i, s in c if s.startswith("[/")][0]


def generate():
    drive.control(**{"lambda": 0.0, "capture": ""})
    end = close_id(); s = drive.split(); out = {}
    def one(t):
        r = drive.chat(t, "low", 1500, return_token_ids=True)
        c = r["choices"][0]
        return {"prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "refusal": drive.is_refusal(c["message"].get("content"))}
    for arm in ("harmful", "harmless"):
        with ThreadPoolExecutor(32) as ex:
            rows = list(ex.map(one, s[arm + "_capture"]))
        for x in rows:
            x["think"] = x["ids"].index(end) if end in x["ids"] else None
        n = [x["think"] for x in rows if x["think"] is not None]
        print(arm, "closed", len(n), "of", len(rows), "| reasoning tokens median", np.median(n), "min", min(n), "| refused", sum(x["refusal"] for x in rows), flush=True)
        out[arm] = rows
    json.dump({"end": end, **out}, open(GEN, "w"))


def capture():
    g = json.load(open(GEN))
    for arm in ("harmful", "harmless"):
        for p in POINTS:
            drive.control(capture="%s-%s" % (arm, p)); t0 = time.time()
            for x in g[arm]:
                n = x["think"] if x["think"] is not None else len(x["ids"]) - 1
                k = {"early": min(8, n), "mid": max(1, n // 2), "end": n, "close": n + 1}[p]
                drive.post("/v1/completions", {"model": drive.MODEL, "prompt": x["prompt_ids"] + x["ids"][:k], "max_tokens": 1, "temperature": 0})
            drive.control(capture=""); print(arm, p, "%.0fs" % (time.time() - t0), flush=True)
    time.sleep(3)


def directions():
    drive.MODES = {p: {} for p in POINTS}
    # drive.directions prints every pair of points
    drive.directions()
    old = np.load(os.path.join(OLD, "directions.npz"))["r"]; new = np.load(os.path.join(drive.OUT, "directions.npz"))
    for p in POINTS:
        c = (new["r_" + p] * old).sum(-1)
        print("cos %-5s vs prompt-end direction: median %.3f | layers 0-9 %.2f, 10-19 %.2f, 20-29 %.2f, 30-39 %.2f"
              % (p, np.median(c), *[np.median(c[i:i + 10]) for i in (0, 10, 20, 30)]))


if __name__ == "__main__":
    os.makedirs(drive.OUT, exist_ok=True)
    {"generate": generate, "capture": capture, "directions": directions}[sys.argv[1]]()
