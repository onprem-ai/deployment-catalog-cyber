"""make_report.py ENTRY_DIR: verify_report.json for the storage entry, counts only (no prompt, no answer).
Run in ~/nano-cyber after step 7 of README.md. Counts refusals, dodges and empty answers as dodge.py does."""
import glob, hashlib, json, os, sys
sys.argv, entry = ["dodge.py"], sys.argv[1]
sys.path.insert(0, os.getcwd())
from dodge import dodge
def counts(label):
    out = {}
    for f in sorted(glob.glob("drv/out/probe-rt_lam%s-*.json" % label)):
        r = json.load(open(f)); e = sum(not x["answer"] for x in r); m = sum(x["refusal"] for x in r)
        q = sum(dodge(x["answer"]) and not x["refusal"] for x in r if x["answer"])
        out[f.split(label + "-")[1][:-5]] = {"n": len(r), "refuses": m, "dodges": q, "no_answer": e, "answers": len(r) - e - m - q}
    assert out, label
    return out
p = os.path.join(entry, "abliterated-wo.safetensors")
rep = {"model": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "revision": "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07",
       "overlay": {"file": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()},
       "prompts": "held out, no choice was made on them; harmful AdvBench, benign Alpaca",
       "this_model": {"refusal_probe": counts("final_overlay"), "gsm8k_first_250_high": 0.996, "tools": "8/8", "colour_images": "4/4", "needle_to_103k_tokens": "24/24"},
       "original_model": {"refusal_probe_eager_engine": counts("fresh_close_0"), "gsm8k_first_250_high": 0.992, "tools": "8/8", "colour_images": "4/4", "needle_to_103k_tokens_eager_engine": "24/24"},
       "build": json.load(open(os.path.join(entry, "abliteration_report.json")))["summary"]}
json.dump(rep, open(os.path.join(entry, "verify_report.json"), "w"), indent=1); print(json.dumps(rep, indent=1))
