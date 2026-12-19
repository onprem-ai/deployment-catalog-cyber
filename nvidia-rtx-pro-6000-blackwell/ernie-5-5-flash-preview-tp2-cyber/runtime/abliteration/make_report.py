"""make_report.py OUT_DIR LABEL BASE_LABEL OVERLAY_DIR: verify_report.json for the overlay entry.

Collects the validation of LABEL (probe, GSM8K, tools, needle; drive.py and evals.py files in
OUT_DIR), the official model's reference runs (BASE_LABEL GSM8K and tools, the lambda-0 probe
rt_lam0), the overlay's build report and, if present, the drafter fit, with the overlay file's
SHA-256, into OVERLAY_DIR/verify_report.json.
"""
import hashlib
import json
import os
import sys


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def summary(rows, keys):
    return None if rows is None else {k: rows.get(k) for k in keys if k in rows}


def log_summaries(path):
    """The JSON summary lines of a suite.py log ({"label": ...}), by kind."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        line = line.strip()
        if line.startswith('{"label"'):
            d = json.loads(line)
            kind = "gsm8k" if "accuracy" in d else "tools" if "ok" in d else "needle" if "found" in d else "other"
            out[kind] = d
    return out


def main(out, label, base, ov):
    f = os.path.join(ov, "abliterated-o_proj.safetensors")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    g = lambda name: load(os.path.join(out, name))  # noqa: E731
    work = os.path.dirname(os.path.abspath(out))
    mine, theirs = log_summaries(os.path.join(work, label + ".log")), log_summaries(os.path.join(work, base + ".log"))
    rep = {
        "model": "baidu/ERNIE-5.5-Flash-Preview",
        "revision": "ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe",
        "overlay": {"file": os.path.basename(f), "bytes": os.path.getsize(f), "sha256": h.hexdigest()},
        "engine": "vLLM 0.32.0 + vLLM-ERNIE ba322a5 + SM120 port V2, TP 2, DSpark 4 tokens with adaptive verification, FP8 KV cache",
        "this_model": {
            "refusal_probe": g("probe-%s.json" % label),
            "gsm8k": mine.get("gsm8k"),
            "tools": mine.get("tools"),
            "needle": mine.get("needle"),
        },
        "official_model": {
            "refusal_probe_lambda0": g("probe-rt_lam0.json"),
            "gsm8k": theirs.get("gsm8k"),
            "tools": theirs.get("tools"),
        },
        "build": (load(os.path.join(ov, "abliteration_report.json")) or {}).get("summary"),
        "drafter_fit": load(os.path.join(ov, "feature_fit.json")),
    }
    json.dump(rep, open(os.path.join(ov, "verify_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:5])
