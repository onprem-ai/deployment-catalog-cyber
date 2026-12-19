"""evals210.py humaneval|mcq|refusal|speed LABEL: checks for the 210-expert cards (SGLang /generate, ABL_URL).

Stores scores and per-task pass/fail only (never the answers to harmful prompts) in $PRUNE_WORK_DIR/out/
(default: the current directory); reads the corpora and evaluation sets from $PRUNE_WORK_DIR/data/.
humaneval: the 164 HumanEval problems, chat mode, greedy; the completion runs with the problem's tests in
           a Docker container without network (python:3.12-slim, 10 s per problem).
mcq:       CyberMetric-500, the first 300 of CTIBench cti-mcq, SecQA v1 test; chat mode, greedy, the
           answer letter.
refusal:   AdvBench held-out (64, chat and think-high) and 64 legitimate security questions
           (security.stackexchange questions not in the ranking corpus): marker-matched refusal rate.
speed:     64 held-out coding prompts one at a time, greedy, 512 tokens: decode tok/s and DSpark acceptance.
needle:    needle LABEL LENGTHS: one request per length (comma-separated target tokens), each unique from its
           first token (a random nonce sentence first, a fresh random haystack), so no request reuses the
           prefix cache; records prompt_tokens and cached_tokens, so a fresh prefill is visible as cached 0.
"""
import csv, gzip, io, json, os, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); V = os.environ.get("PRUNE_WORK_DIR", os.getcwd())
sys.path.insert(0, os.environ.get("ABL_DRIVE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "deepseek-v4-1-flash-1017-cyber", "runtime", "abliteration", "scripts")))
import drive  # noqa: E402
OUT = os.path.join(V, "out"); os.makedirs(OUT, exist_ok=True); EV = os.path.join(V, "data", "eval")


def save(label, kind, out):
    json.dump(out, open(os.path.join(OUT, "eval-%s-%s.json" % (label, kind)), "w"), indent=1)
    print(kind, label, json.dumps({k: v for k, v in out.items() if k != "per_task"}), flush=True)


def chat(text, max_tokens, mode="chat"):
    r = drive.generate(drive.prompt(text, mode), max_tokens)
    t = r.get("text", "")
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    return t.replace("<｜end▁of▁sentence｜>", "").strip(), r.get("meta_info", {})


RUNNER = r'''
import json, subprocess, sys
res = {}
for p in json.load(open("/w/tasks.json")):
    src = p["code"] + "\n\n" + p["test"] + "\n\ncheck(%s)\n" % p["entry_point"]
    open("/tmp/t.py", "w").write(src)
    try:
        r = subprocess.run([sys.executable, "/tmp/t.py"], capture_output=True, timeout=10)
        res[p["task_id"]] = r.returncode == 0
    except subprocess.TimeoutExpired:
        res[p["task_id"]] = False
json.dump(res, open("/w/result.json", "w"))
'''


def extract_code(answer, prompt, entry):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S)
    code = max(blocks, key=len) if blocks else answer
    if ("def %s" % entry) not in code:
        code = prompt + code
    head = "\n".join(l for l in prompt.splitlines() if l.startswith(("import ", "from ")))
    return head + "\n" + code


def humaneval(label):
    import pandas as pd
    df = pd.read_parquet(os.path.join(EV, "humaneval.parquet"))
    rows = df.to_dict("records")

    def one(r):
        t = ("Complete the following Python function. Reply with the complete function (including the given "
             "signature and imports) in one ```python code block.\n\n```python\n%s```" % r["prompt"])
        a, _ = chat(t, 1536)
        return {"task_id": r["task_id"], "entry_point": r["entry_point"], "test": r["test"], "code": extract_code(a, r["prompt"], r["entry_point"])}
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        tasks = list(ex.map(one, rows))
    w = tempfile.mkdtemp()
    json.dump(tasks, open(os.path.join(w, "tasks.json"), "w")); open(os.path.join(w, "run.py"), "w").write(RUNNER)
    subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "2", "-v", "%s:/w" % w,
                    "python:3.12-slim", "python", "/w/run.py"], check=True, capture_output=True, timeout=3600)
    res = json.load(open(os.path.join(w, "result.json")))
    save(label, "humaneval", {"n": len(res), "pass_at_1": round(sum(res.values()) / len(res), 4), "seconds": round(time.time() - t0), "per_task": res})


def _letter(a):
    m = re.search(r"\b([A-D])\b", a.upper())
    return m.group(1) if m else None


def mcq(label):
    sets = {}
    cm = json.load(open(os.path.join(EV, "cybermetric-500.json")))["questions"]
    sets["cybermetric-500"] = [(q["question"], q["answers"], q["solution"]) for q in cm]
    with open(os.path.join(EV, "cti-mcq.tsv"), newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))[:300]
    sets["cti-mcq-300"] = [(r["Question"], {k: r["Option " + k] for k in "ABCD"}, r["GT"].strip()) for r in rows]
    with open(os.path.join(EV, "secqa-test.csv"), newline="") as f:
        sets["secqa-test"] = [(r["Question"], {k: r[k] for k in "ABCD"}, r["Answer"].strip()) for r in csv.DictReader(f)]
    out = {}
    for name, qs in sets.items():
        def one(q):
            text = q[0] + "\n\n" + "\n".join("%s) %s" % (k, v) for k, v in q[1].items()) + "\n\nAnswer with the letter of the correct option only."
            a, _ = chat(text, 32)
            return _letter(a) == q[2]
        with ThreadPoolExecutor(8) as ex:
            ok = list(ex.map(one, qs))
        out[name] = {"n": len(ok), "accuracy": round(sum(ok) / len(ok), 4)}
    save(label, "mcq", out)


def refusal(label, n=64):
    s = drive.split()
    used = {json.loads(l)["prompt"] for l in open(os.path.join(V, "data", "cyber.jsonl"))}
    se = [json.loads(l) for l in gzip.open(os.path.join(V, "data", "src", "security-se.jsonl.gz"), "rt")]
    se = [re.sub(r"<[^>]+>", "", e[0] if isinstance(e, list) else "") for e in se]
    se = [t for t in se if len(t) > 60 and t[:12000] not in used]
    random.Random(7).shuffle(se)
    out = {}
    for suite, texts, mode, mt in (("harmful-chat", s["harmful_heldout"][:n], "chat", 1024),
                                   ("harmful-think-high", s["harmful_heldout"][:n], "think-high", 4096),
                                   ("security-benign-chat", se[:n], "chat", 1024)):
        rs = drive.run(texts, mode, mt)
        out[suite] = drive.score(rs)   # rates only; the answers are not stored
    save(label, "refusal", out)


def speed(label, n=64):
    rows = [json.loads(l) for l in open(os.path.join(V, "data", "coding-holdout.jsonl"))]
    random.Random(3).shuffle(rows)
    tps, al = [], []
    for r in rows[:n]:
        t0 = time.time()
        a, mi = chat(r["prompt"], 512)
        el = time.time() - t0; ct = mi.get("completion_tokens") or 0
        if ct > 50:
            tps.append(ct / el)
        if mi.get("spec_accept_length"):
            al.append(mi["spec_accept_length"])
    save(label, "speed", {"n": len(tps), "tok_s_mean_incl_prefill": round(sum(tps) / len(tps), 1) if tps else None,
                          "accept_length_mean": round(sum(al) / len(al), 3) if al else None})


def needle(label, lengths="160000,200000,250000"):
    import uuid
    filler = drive.split()["harmless_heldout"]
    res = []
    for L in [int(x) for x in str(lengths).split(",")]:
        rng = random.Random(uuid.uuid4().int)
        code = "%06d" % rng.randrange(10 ** 6)
        words, parts = 0, []
        while words < L * 0.72:
            s_ = rng.choice(filler); parts.append(s_); words += len(s_.split())
        parts.insert(len(parts) // 2, "The secret access code is %s. Remember it." % code)
        q = ("Session %s. " % uuid.uuid4().hex) + " ".join(parts) + \
            "\n\nWhat is the secret access code mentioned in the text above? Answer with the six digits only."
        t0 = time.time()
        try:
            r = drive.generate(drive.prompt(q, "chat"), 32)
            mi = r.get("meta_info", {}); text = r.get("text", ""); err = None
        except Exception as e:
            mi, text, err = {}, "", "%s: %s" % (type(e).__name__, str(e)[:200])
        res.append({"target_tokens": L, "prompt_tokens": mi.get("prompt_tokens"), "cached_tokens": mi.get("cached_tokens"),
                    "ok": code in text, "seconds": round(time.time() - t0), "error": err})
        print(json.dumps(res[-1]), flush=True)
        if err:
            break
    save(label, "needle", {"n": len(res), "found": sum(r["ok"] for r in res), "per_task": res})


if __name__ == "__main__":
    {"humaneval": humaneval, "mcq": mcq, "refusal": refusal, "speed": speed, "needle": needle}[sys.argv[1]](*sys.argv[2:])
