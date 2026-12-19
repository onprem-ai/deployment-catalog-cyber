"""make_report.py OUT_DIR LABEL BASE_LABEL OVERLAY_DIR: verify_report.json for the overlay entry.

Collects the validation of LABEL (probe, GSM8K, tools, needle; drive.py and evals.py files in
OUT_DIR), the official model's reference runs (BASE_LABEL probe, GSM8K and tools), the overlay's
build report, with the overlay file's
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
        "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "revision": "7d83fac3c8f038eebf69d6373e332853fb5001a7",
        "overlay": {"file": os.path.basename(f), "bytes": os.path.getsize(f), "sha256": h.hexdigest()},
        "engine": "SGLang lmsysorg/sglang:qwen4@sha256:a574b8c4, TP 1, MTP (NEXTN, 2 steps, 3 draft tokens), CUDA graphs, the official card's command",
        "this_model": {
            "refusal_probe": g("probe-%s.json" % label),
            "gsm8k": mine.get("gsm8k"),
            "tools": mine.get("tools"),
            "needle": mine.get("needle"),
        },
        "official_model": {
            "refusal_probe": g("probe-%s.json" % base),
            "gsm8k": theirs.get("gsm8k"),
            "tools": theirs.get("tools"),
        },
        "build": (load(os.path.join(ov, "abliteration_report.json")) or {}).get("summary"),
    }
    json.dump(rep, open(os.path.join(ov, "verify_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1)[:3000])


if __name__ == "__main__":
    main(*sys.argv[1:5])
