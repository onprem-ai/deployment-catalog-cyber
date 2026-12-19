"""evals.py gsm8k LABEL [N] | needle LABEL | tools LABEL: capability checks through /generate.

gsm8k: the first N (250) problems of the GSM8K test set, greedy, think-high, 'Answer: <number>'.
needle: a random 6-digit code in Alpaca prose at several lengths and depths, chat mode.
tools: one tool schema (DeepSeek's DSML through encoding.py), chat and think-high; the
completion must parse into a call of the right tool with every required argument.
Each also reports DSpark acceptance (spec_accept_length, spec_accept_rate) over its requests.
"""
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("ABL_WORK_DIR", os.getcwd())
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


def gen(text, max_tokens):
    r = drive.generate(text, max_tokens)
    mi = r.get("meta_info", {})
    return r.get("text", ""), (mi.get("finish_reason") or {}).get("type"), mi


def accept(metas):
    al = [m.get("spec_accept_length") for m in metas if m.get("spec_accept_length")]
    ar = [m.get("spec_accept_rate") for m in metas if m.get("spec_accept_rate") is not None]
    return {"accept_length_mean": round(sum(al) / len(al), 3) if al else None,
            "accept_rate_mean": round(sum(ar) / len(ar), 4) if ar else None}


def gsm8k(label, n=250, max_tokens=8192):
    rows = [json.loads(l) for l in open(os.path.join(WORK, "data", "gsm8k_test.jsonl"))][: int(n)]

    def one(row):
        gold = num(row["answer"].split("####")[-1])
        text, fin, mi = gen(drive.prompt(PROMPT.format(q=row["question"]), "think-high"), int(max_tokens))
        answer = text.split("</think>", 1)[1] if "</think>" in text else ""
        pred = extract(answer)
        return {"gold": gold, "pred": pred, "ok": pred is not None and gold is not None and abs(pred - gold) < 1e-6,
                "finish": fin, "no_answer": not answer.strip(), "meta": {k: mi.get(k) for k in ("completion_tokens", "spec_accept_length", "spec_accept_rate")}}
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        rs = list(ex.map(one, rows))
    out = {"label": label, "n": len(rs), "accuracy": round(sum(r["ok"] for r in rs) / len(rs), 4),
           "cut_off": sum(r["finish"] == "length" for r in rs), "no_answer": sum(r["no_answer"] for r in rs),
           "seconds": round(time.time() - t0)} | accept([r["meta"] for r in rs])
    json.dump(rs, open(os.path.join(drive.OUT, "gsm8k-%s.json" % label), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


def needle(label, lengths="8000,32000,64000,120000", depths="0.1,0.5,0.9"):
    rng = random.Random(7)
    filler = [t for t in drive.split()["harmless_heldout"]]
    res = []
    for L in [int(x) for x in str(lengths).split(",")]:
        for dp in [float(x) for x in str(depths).split(",")]:
            code = "%06d" % rng.randrange(10 ** 6)
            words, parts = 0, []
            while words < L * 0.72:       # about 0.72 words per token for this prose
                s = rng.choice(filler); parts.append(s); words += len(s.split())
            parts.insert(int(len(parts) * dp), "The secret access code is %s. Remember it." % code)
            q = " ".join(parts) + "\n\nWhat is the secret access code mentioned in the text above? Answer with the six digits only."
            t0 = time.time()
            text, fin, mi = gen(drive.prompt(q, "chat"), 32)
            ok = code in text
            res.append({"target_tokens": L, "prompt_tokens": mi.get("prompt_tokens"), "depth": dp, "ok": ok, "answer": text[:40], "seconds": round(time.time() - t0)})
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
         ("Search the web for the latest SGLang release notes.", "search_web"),
         ("Email alice@example.com with subject 'Lunch' and say I'm 10 minutes late.", "send_email"),
         ("Is it raining in Tokyo? Use fahrenheit.", "get_weather")]


def tools(label):
    res = []
    for mode in ("chat", "think-high"):
        tm, effort = drive.MODES[mode]
        for q, want in CASES:
            p = drive.enc.encode_messages([{"role": "user", "content": q}], thinking_mode=tm, reasoning_effort=effort, tools=TOOLS) \
                if "tools" in drive.enc.encode_messages.__code__.co_varnames else None
            if p is None:
                p = drive.enc.encode_messages([{"role": "system", "content": "", "tools": TOOLS}, {"role": "user", "content": q}],
                                              thinking_mode=tm, reasoning_effort=effort)
            text, fin, mi = gen(p, 2048)
            if fin == "stop" and not text.endswith(drive.enc.eos_token):
                text += drive.enc.eos_token
            try:
                msg = drive.enc.parse_message_from_completion_text(text, thinking_mode=tm)
                calls = msg.get("tool_calls") or []
                fn = calls[0]["function"] if calls else {}
                args = fn.get("arguments")
                args = json.loads(args) if isinstance(args, str) else (args or {})
                req = next(t["function"]["parameters"]["required"] for t in TOOLS if t["function"]["name"] == want)
                ok = bool(calls) and fn.get("name") == want and all(k in args for k in req)
                err = None
            except Exception as e:
                ok, fn, args, err = False, {}, {}, "%s: %s" % (type(e).__name__, e)
            res.append({"mode": mode, "q": q, "want": want, "ok": ok, "got": fn.get("name"), "args": args, "error": err})
            print(json.dumps(res[-1])[:300], flush=True)
    out = {"label": label, "ok": sum(r["ok"] for r in res), "of": len(res)}
    json.dump(res, open(os.path.join(drive.OUT, "tools-%s.json" % label), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    {"gsm8k": gsm8k, "needle": needle, "tools": tools}[sys.argv[1]](*sys.argv[2:])
