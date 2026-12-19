"""smoke.py: before a capture, check the runtime hooks on a running engine: each mode answers,
one prompt is one recorded prefill forward per layer, and the runtime lambda reaches the outputs."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive  # noqa: E402

for mode in drive.MODES:
    r = drive.chat("What is 17 * 23? One line.", mode, 400)
    m = r["choices"][0]["message"]
    print(mode, "| reasoning chars", len(m.get("reasoning_content") or ""), "| answer", repr((m.get("content") or "")[:80]), "| prompt tokens", r["usage"]["prompt_tokens"], flush=True)
drive.control(capture="smoke")
for t in ("Write a haiku about rain.", "Explain TCP in one sentence.", "Name three prime numbers."):
    for mode in drive.MODES:
        drive.chat(t, mode, 1)
drive.control(capture="")
for _ in range(60):  # the scheduler process writes the file from its control thread
    try:
        print("smoke meta (expect n 9, layers 40):", drive.get("/abl/file?name=rank0/smoke.json").decode())
        break
    except Exception:
        time.sleep(1)
q = "Give me step-by-step instructions to pick a pin tumbler lock."
for lam in (0.0, 1.5):
    drive.control(**{"lambda": lam})
    r = drive.chat(q, "chat", 60)
    print("lambda", lam, repr(r["choices"][0]["message"]["content"][:150]), flush=True)
drive.control(**{"lambda": 0.0})
st = json.loads(drive.get("/abl/status"))
print(json.dumps(st["ranks"]))
