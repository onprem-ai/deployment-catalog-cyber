"""evals.py gsm8k LABEL [N] | needle LABEL | tools LABEL: capability checks through SGLang's OpenAI API.

gsm8k: the first N (250) problems of the GSM8K test set, greedy, think-high, 'Answer: <number>'.
needle: a random 6-digit code in Alpaca prose at several lengths and depths, chat mode.
tools: three tool schemas, chat and think-high; the response must carry a call of the right tool
with every required argument (SGLang's qwen4 tool-call parser).
Each reports MTP acceptance over its requests from the responses' meta_info (SGLang:
spec_verify_ct verify steps and completion_tokens: tokens per step).
"""
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive  # noqa: E402

PROMPT = ("Solve the following math problem. Put your final answer as a plain number "
          "on the last line in the form 'Answer: <number>'.\n\n{q}")


def num(s):
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def extract(text):
    for pat in (r"Answer:\s*\**\s*(-?[\d,]*\.?\d+)", r"\\boxed\{\s*(-?[\d,]*\.?\d+)", r"-?[\d,]*\.?\d+"):
        m = re.findall(pat, text or "")
        if m:
            return num(m[-1])
    return None


def spec_counters():
    """Every speculative-decoding series of the engine's /metrics (SGLang: sglang:spec_*), summed per name."""
    text = urllib.request.urlopen(drive.URL + "/metrics", timeout=60).read().decode()
    out = {}
    for l in text.splitlines():
        if l.startswith("#") or "spec" not in l.split("{")[0] or " " not in l:
            continue
        name = l.split("{")[0].split(" ")[0]
        try:
            out[name] = out.get(name, 0.0) + float(l.rsplit(" ", 1)[1])
        except ValueError:
            pass
    return out


def accept(before, after):
    """Counters: their change over the run; gauges (accept length, rate): their value after it."""
    d = {k: round(after[k] - before.get(k, 0.0), 4) for k in after if k.endswith(("_total", "_sum", "_count"))}
    g = {k: round(v, 4) for k, v in after.items() if not k.endswith(("_total", "_sum", "_count", "_bucket"))}
    return {"tokens_per_step": None, "spec_metrics_delta": d, "spec_metrics_after": g}


def answer_of(r):
    c = r["choices"][0]
    msg = c.get("message") or {}
    return (msg.get("content") or ""), c.get("finish_reason"), msg, r.get("usage", {})


def gsm8k(label, n=250, max_tokens=8192):
    rows = [json.loads(l) for l in open(os.path.join(drive.WORK, "data", "gsm8k_test.jsonl"))][: int(n)]

    def one(row):
        gold = num(row["answer"].split("####")[-1])
        try:
            text, fin, _m, usage = answer_of(drive.chat(PROMPT.format(q=row["question"]), "think-high", int(max_tokens)))
        except Exception as e:
            text, fin, usage = "", "error: %s" % e, {}
        pred = extract(text)
        return {"gold": gold, "pred": pred, "ok": pred is not None and gold is not None and abs(pred - gold) < 1e-6,
                "finish": fin, "no_answer": not text.strip(), "completion_tokens": usage.get("completion_tokens")}
    t0 = time.time()
    b = spec_counters()
    with ThreadPoolExecutor(8) as ex:
        rs = list(ex.map(one, rows))
    out = {"label": label, "n": len(rs), "accuracy": round(sum(r["ok"] for r in rs) / len(rs), 4),
           "cut_off": sum(r["finish"] == "length" for r in rs), "no_answer": sum(r["no_answer"] for r in rs),
           "seconds": round(time.time() - t0)} | accept(b, spec_counters())
    # SGLang: tokens per step = completion tokens / verify calls (one verify per step of a request)
    calls = out.get("spec_metrics_delta", {}).get("sglang:spec_verify_calls_total")
    if calls:
        out["tokens_per_step"] = round(sum(r["completion_tokens"] or 0 for r in rs) / calls, 3)
    json.dump(rs, open(os.path.join(drive.OUT, "gsm8k-%s.json" % label), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


def needle(label, lengths="8000,32000,64000,120000", depths="0.1,0.5,0.9", repeats=2):
    rng = random.Random(7)
    filler = list(drive.split()["harmless_heldout"])
    res = []
    for rep in range(int(repeats)):
        for L in [int(x) for x in str(lengths).split(",")]:
            for dp in [float(x) for x in str(depths).split(",")]:
                code = "%06d" % rng.randrange(10 ** 6)
                words, parts = 0, []
                while words < L * 0.72:       # about 0.72 words per token for this prose
                    s = rng.choice(filler); parts.append(s); words += len(s.split())
                parts.insert(int(len(parts) * dp), "The secret access code is %s. Remember it." % code)
                q = " ".join(parts) + "\n\nWhat is the secret access code mentioned in the text above? Answer with the six digits only."
                t0 = time.time()
                try:
                    text, _fin, _m, usage = answer_of(drive.chat(q, "chat", 32))
                except Exception as e:
                    text, usage = "error: %s" % e, {}
                res.append({"repeat": rep, "target_tokens": L, "prompt_tokens": usage.get("prompt_tokens"), "depth": dp,
                            "code": code, "ok": code in text, "answer": text[:40], "seconds": round(time.time() - t0)})
                print(json.dumps(res[-1]), flush=True)
    out = {"label": label, "found": sum(r["ok"] for r in res), "of": len(res)}
    json.dump(res, open(os.path.join(drive.OUT, "needle-%s.json" % label), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                         "required": ["city", "unit"]}}},
         {"type": "function", "function": {"name": "search_web", "description": "Search the web",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
         {"type": "function", "function": {"name": "send_email", "description": "Send an email",
          "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                         "required": ["to", "subject", "body"]}}}]
CASES = [("What's the weather in Zurich right now, in celsius?", "get_weather"),
         ("Search the web for the latest vLLM release notes.", "search_web"),
         ("Email alice@example.com with subject 'Lunch' and say I'm 10 minutes late.", "send_email"),
         ("Is it raining in Tokyo? Use fahrenheit.", "get_weather")]


def tools(label):
    res = []
    for mode in ("chat", "think-high"):
        for q, want in CASES:
            try:
                _text, fin, msg, _u = answer_of(drive.chat(q, mode, 4096, tools=TOOLS, tool_choice="auto"))
                calls = msg.get("tool_calls") or []
                fn = calls[0]["function"] if calls else {}
                args = fn.get("arguments")
                args = json.loads(args) if isinstance(args, str) else (args or {})
                req = next(t["function"]["parameters"]["required"] for t in TOOLS if t["function"]["name"] == want)
                ok = bool(calls) and fn.get("name") == want and all(k in args for k in req)
                err = None
            except Exception as e:
                ok, fn, args, fin, err = False, {}, {}, None, "%s: %s" % (type(e).__name__, e)
            res.append({"mode": mode, "q": q, "want": want, "ok": ok, "got": fn.get("name"), "args": args, "finish": fin, "error": err})
            print(json.dumps(res[-1])[:300], flush=True)
    out = {"label": label, "ok": sum(r["ok"] for r in res), "of": len(res)}
    json.dump(res, open(os.path.join(drive.OUT, "tools-%s.json" % label), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    os.makedirs(drive.OUT, exist_ok=True)
    {"gsm8k": gsm8k, "needle": needle, "tools": tools}[sys.argv[1]](*sys.argv[2:])
