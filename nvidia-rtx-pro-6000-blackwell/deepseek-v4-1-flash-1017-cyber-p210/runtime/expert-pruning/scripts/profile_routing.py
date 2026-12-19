"""profile_routing.py SUITE CORPUS.jsonl OUT_DIR: per-expert routing statistics of one corpus.

Talks to SGLang directly (ABL_URL, an SSH tunnel to the replica's port, default
http://127.0.0.1:18080). Arms the routing counters of abl41.py (POST /abl/control {"routing": SUITE}),
sends every prompt of the corpus as one user message (ABL_CONCURRENCY requests at a time, at most
ABL_MAX_TOKENS answer tokens), disarms (which writes rank<r>/routing-SUITE.pt) and downloads rank 0's
file into OUT_DIR. ABL_MODE=chat (default) sends it to /v1/chat/completions; ABL_MODE=think-high or
think-max builds the prompt with DeepSeek's encoding (thinking on) and sends it to /generate, so the
generated tokens are the model's reasoning and answer. Answers are not stored; only token counts are
logged.
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("ABL_URL", "http://127.0.0.1:18080")
CONC = int(os.environ.get("ABL_CONCURRENCY", "8")); MAXT = int(os.environ.get("ABL_MAX_TOKENS", "128"))
MODE = os.environ.get("ABL_MODE", "chat")
if MODE != "chat":
    sys.path.insert(0, os.environ.get("ABL_DRIVE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "deepseek-v4-1-flash-1017-cyber", "runtime", "abliteration", "scripts")))
    import drive  # noqa: E402  (DeepSeek's encoding for the thinking prompt)


def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")


def get(path, timeout=600):
    return urllib.request.urlopen(URL + path, timeout=timeout).read()


def main():
    suite, corpus, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open(corpus)]
    model = json.loads(get("/v1/models"))["data"][0]["id"]
    post("/abl/control", {"routing": suite})
    time.sleep(2)
    st = json.loads(get("/abl/status"))
    armed = {r: v.get("routing_suite") for r, v in st["ranks"].items()}
    if not all(s == suite for s in armed.values()) or not armed:
        raise SystemExit("routing not armed on every rank: %s" % armed)
    t0 = time.time(); done = [0, 0, 0, 0]  # requests, prompt tokens, completion tokens, errors

    def one(r):
        try:
            if MODE == "chat":
                d = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": r["prompt"]}],
                                                   "max_tokens": MAXT, "temperature": 0.6, "top_p": 0.95, "seed": 1})
                u = d.get("usage") or {}
                done[1] += u.get("prompt_tokens", 0); done[2] += u.get("completion_tokens", 0)
            else:
                d = post("/generate", {"text": drive.prompt(r["prompt"], MODE),
                                       "sampling_params": {"max_new_tokens": MAXT, "temperature": 0.6, "top_p": 0.95}})
                mi = d.get("meta_info") or {}
                done[1] += mi.get("prompt_tokens", 0); done[2] += mi.get("completion_tokens", 0)
        except Exception as e:
            done[3] += 1
            if done[3] <= 5:
                print("error:", type(e).__name__, str(e)[:200], flush=True)
        done[0] += 1
        if done[0] % 250 == 0:
            el = time.time() - t0
            print("%s %d/%d requests, %d prompt + %d completion tokens, %d errors, %.0f s (%.0f prompt tok/s)"
                  % (suite, done[0], len(rows), done[1], done[2], done[3], el, done[1] / el), flush=True)

    with ThreadPoolExecutor(CONC) as ex:
        list(ex.map(one, rows))
    post("/abl/control", {"routing": ""})
    time.sleep(5)
    data = get("/abl/file?name=rank0/routing-%s.pt" % suite)
    open(os.path.join(out, "routing-%s.pt" % suite), "wb").write(data)
    meta = {"suite": suite, "corpus": os.path.basename(corpus), "requests": done[0], "prompt_tokens": done[1],
            "completion_tokens": done[2], "errors": done[3], "seconds": round(time.time() - t0), "max_tokens": MAXT, "mode": MODE,
            "concurrency": CONC, "model": model}
    json.dump(meta, open(os.path.join(out, "routing-%s.json" % suite), "w"), indent=1)
    print("DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
