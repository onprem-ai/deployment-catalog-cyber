"""fetch_inputs.py: download everything the pipeline reads into $ABL_WORK_DIR (default: the current directory).

  data/harmful_behaviors.csv   AdvBench (llm-attacks/llm-attacks, data/advbench/), commit a62d1307
  data/alpaca_data.json        Alpaca (tatsu-lab/stanford_alpaca), commit f1349621
  data/gsm8k_test.jsonl        GSM8K test set (openai/grade-school-math), commit b0bb162a
  encoding/encoding.py         DeepSeek's prompt encoding from the model repository (MIT)
  index.json                   the checkpoint's model.safetensors.index.json
  orig/<tensor>.bin, orig/meta.json
                               every attn.wo_b weight and scale (86 tensors, 1.7 GB), read by HTTP range
                               requests from the shards, so the 510 GB checkpoint is never downloaded
All from deepseek-ai/DeepSeek-V4.1-Flash-1017 at 1bae0e1088993b9b82de08f59de5be5a34e42170.
"""
import json
import os
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORK = os.environ.get("ABL_WORK_DIR", os.getcwd())
REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"
BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/%s/" % REV
DATA = [
    ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/a62d1307e38b3a076e614b20781c785fd860d813/data/advbench/harmful_behaviors.csv", "data/harmful_behaviors.csv"),
    ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/f13496211289def0ff88ae673389ae14a818b4b3/alpaca_data.json", "data/alpaca_data.json"),
    ("https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl", "data/gsm8k_test.jsonl"),
    (BASE + "encoding/encoding.py", "encoding/encoding.py"),
    (BASE + "model.safetensors.index.json", "index.json"),
]


def fetch(url, rel):
    path = os.path.join(WORK, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        open(path, "wb").write(urllib.request.urlopen(url, timeout=600).read())


def rng(url, a, b):
    err = None
    for _ in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (a, b)}), timeout=600).read()
        except Exception as e:  # retried, then raised
            err = e
    raise err


def main():
    for url, rel in DATA:
        fetch(url, rel)
    wm = json.load(open(os.path.join(WORK, "index.json")))["weight_map"]
    names = sorted(k for k in wm if ".attn.wo_b." in k)
    headers = {}

    def head(shard):
        n = struct.unpack("<Q", rng(BASE + shard, 0, 7))[0]
        return shard, n, json.loads(rng(BASE + shard, 8, 8 + n - 1))
    with ThreadPoolExecutor(8) as ex:
        for shard, n, h in ex.map(head, sorted({wm[k] for k in names})):
            headers[shard] = (n, h)
    os.makedirs(os.path.join(WORK, "orig"), exist_ok=True)

    def get(k):
        shard = wm[k]; n, h = headers[shard]; a, b = h[k]["data_offsets"]
        path = os.path.join(WORK, "orig", k + ".bin")
        if not (os.path.exists(path) and os.path.getsize(path) == b - a):
            data = rng(BASE + shard, 8 + n + a, 8 + n + b - 1)
            if len(data) != b - a:
                raise ValueError("short read of %s" % k)
            open(path, "wb").write(data)
        return k, {"shard": shard, "dtype": h[k]["dtype"], "shape": h[k]["shape"], "bytes": b - a}
    meta = {}
    with ThreadPoolExecutor(8) as ex:
        for k, m in ex.map(get, names):
            meta[k] = m
    json.dump(meta, open(os.path.join(WORK, "orig", "meta.json"), "w"), indent=1)
    print("%d tensors, %d MiB" % (len(meta), sum(m["bytes"] for m in meta.values()) >> 20))


if __name__ == "__main__":
    main()
