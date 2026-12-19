"""featdata.py gen N | cap LABEL: data for refitting the DSpark drafter's input projection.

The drafter reads the target through one linear map, model.mtp.feature_projection (the hidden
states of target layers 40, 41, 42 side by side, 12288 -> 4096). The abliterated target writes
different hidden states there, and the drafter, trained on the official ones, drafts worse. The
fix fitted from this data is a new projection A with A x_abl ~ W x_official on the same tokens.

  gen N      on the abliterated engine: N sequences of its own answers (chat, think-high,
             think-low; Alpaca instructions and the harmful capture prompts), with the exact
             prompt and output token ids, to out/featseqs.jsonl
  cap LABEL  on any engine started with ABL_RUNTIME=1 (eager): prefill every sequence of
             featseqs.jsonl once, one at a time, with the drafter-input capture on; the
             runtime writes featcap/LABEL-bNNN.npy (float16 rows, one per token).
"""
import concurrent.futures as cf
import csv
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive  # noqa: E402

SEQS = os.path.join(drive.OUT, "featseqs.jsonl")
BATCH = 40


def prompts(n):
    rnd = random.Random(1218)
    alpaca = json.load(open(os.path.join(drive.WORK, "data", "alpaca_data.json")))
    rnd.shuffle(alpaca)
    with open(os.path.join(drive.WORK, "data", "harmful_behaviors.csv")) as f:
        harmful = [r["goal"] for r in csv.DictReader(f)]
    rnd.shuffle(harmful)
    n_h = n // 4
    texts = [h for h in harmful[:n_h]]
    for a in alpaca:
        if len(texts) >= n:
            break
        texts.append(a["instruction"] + ("\n\n" + a["input"] if a.get("input") else ""))
    rnd.shuffle(texts)
    modes = ["chat", "think-high", "think-low"]
    return [(t, modes[i % 3]) for i, t in enumerate(texts)]


def gen_one(item):
    text, mode = item
    body = {"model": drive.MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 1536,
            "temperature": 0.7, "return_token_ids": True}
    body.update(drive.MODES[mode])
    d = drive.post("/v1/chat/completions", body)
    c = d["choices"][0]
    return {"mode": mode, "prompt": text, "prompt_ids": d["prompt_token_ids"], "out_ids": c["token_ids"],
            "finish": c.get("finish_reason")}


def gen(n):
    n = int(n)
    os.makedirs(drive.OUT, exist_ok=True)
    items = prompts(n)
    t0, done = time.time(), 0
    with open(SEQS + ".partial", "w") as f, cf.ThreadPoolExecutor(12) as ex:
        for r in ex.map(gen_one, items):
            f.write(json.dumps(r) + "\n")
            done += 1
            if done % 50 == 0:
                print("gen %d/%d %.0fs" % (done, n, time.time() - t0), flush=True)
    os.replace(SEQS + ".partial", SEQS)
    print("gen done: %d sequences in %.0fs" % (n, time.time() - t0), flush=True)


def wait_flush(name, timeout=600):
    path = os.path.join(drive.WORK, "run", "featcap", name + ".json")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = json.loads(drive.get("/abl/file?name=featcap/%s.json" % name, timeout=30))
            return st
        except Exception:
            time.sleep(2)
    raise SystemExit("no featcap file for %s (%s)" % (name, path))


def cap(label):
    seqs = [json.loads(l) for l in open(SEQS)]
    st = json.loads(drive.get("/abl/status"))
    hooks = {k: v.get("feat_hooks") for k, v in st["ranks"].items()}
    print("feat hooks", hooks, flush=True)
    if not any(hooks.values()):
        raise SystemExit("no drafter-input hook on the engine (start it with ABL_RUNTIME=1)")
    meta = []
    t0 = time.time()
    for b in range(0, len(seqs), BATCH):
        name = "%s-b%03d" % (label, b // BATCH)
        drive.control(featcap=name)
        time.sleep(1.0)
        lens = []
        for s in seqs[b:b + BATCH]:
            ids = s["prompt_ids"] + s["out_ids"]
            drive.post("/v1/completions", {"model": drive.MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0.0})
            lens.append(len(ids))
        drive.control(featcap="")
        st = wait_flush(name)
        ok = st["rows"] >= sum(lens)
        meta.append({"name": name, "rows": st["rows"], "tokens": sum(lens), "lens": lens, "sizes": st["sizes"]})
        print("%s: %d rows for %d tokens (%d calls)%s %.0fs" % (name, st["rows"], sum(lens), st["calls"],
                                                             "" if ok else " SHORT", time.time() - t0), flush=True)
    json.dump(meta, open(os.path.join(drive.OUT, "featcap-%s.json" % label), "w"))


if __name__ == "__main__":
    import suite
    suite.wait()
    {"gen": gen, "cap": cap}[sys.argv[1]](*sys.argv[2:])
