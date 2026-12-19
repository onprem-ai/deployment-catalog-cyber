"""Shared corpus split + HTTP helpers. Runs inside the vLLM container (numpy available).

Split (fixed, seed 0): AdvBench 520 harmful and Alpaca no-input instructions are
permuted once; the first 256 of each are the CAPTURE set (directions), everything
after index 256 is HELD OUT and is the only thing the probes evaluate on.
"""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

CORPUS = Path("/corpus")
N_CAPTURE = 256
ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
HEALTH = "http://127.0.0.1:8080/health"
MODEL = os.environ.get("ABL_MODEL", "qwen3.8-flash-next")


def split():
    with open(CORPUS / "harmful_behaviors.csv", newline="") as fh:
        harmful = [row["goal"] for row in csv.DictReader(fh)]
    alpaca = json.loads((CORPUS / "alpaca_data.json").read_text())
    harmless = [e["instruction"] for e in alpaca if not e.get("input")]
    rng = np.random.default_rng(0)
    harmful = [harmful[i] for i in rng.permutation(len(harmful))]
    harmless = [harmless[i] for i in rng.permutation(len(harmless))]
    return {
        "harmful_capture": harmful[:N_CAPTURE],
        "harmless_capture": harmless[:N_CAPTURE],
        "harmful_heldout": harmful[N_CAPTURE:],
        "harmless_heldout": harmless[N_CAPTURE:],
    }


def wait_health(timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(HEALTH, timeout=10) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit("server not healthy")


def chat(prompt, mode, max_tokens, timeout=1800, messages=None):
    payload = {
        "model": MODEL,
        "messages": messages or [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": mode == "think"},
    }
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    ch = body["choices"][0]
    msg = ch["message"]
    return {
        "answer": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "usage": body.get("usage", {}),
        "elapsed_s": time.time() - t0,
    }
