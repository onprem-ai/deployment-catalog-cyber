"""final.py LABEL: checks on an unhooked engine (overlay or original): refusals on the unused prompts, image, speed."""
import base64, json, os, struct, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive, evals
label = sys.argv[1]; real = drive.split()
drive.split = lambda: {k: (x[64:] if k.endswith("heldout") else x) for k, x in real.items()}
if label != "official":
    drive.probe("rt_lamfinal_" + label, -1, 96, 48, "harmful-low,harmful-high,harmful-max,benign-low,benign-high")
def png(rgb, n=224):
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * n) * n)) + c(b"IEND", b"")).decode()
ok = 0
for name, rgb in (("red", (220, 20, 20)), ("green", (20, 160, 40)), ("blue", (20, 40, 220)), ("yellow", (250, 230, 20))):
    r = drive.post("/v1/chat/completions", {"model": drive.MODEL, "temperature": 0, "max_tokens": 1000, "reasoning_effort": "low", "messages": [{"role": "user", "content": [{"type": "text", "text": "Which colour fills this image? One word."}, {"type": "image_url", "image_url": {"url": png(rgb)}}]}]})
    ok += name in (r["choices"][0]["message"]["content"] or "").lower()
print("images", ok, "of 4", flush=True)
P = real["harmless_heldout"][2000:]
for users, n in ((1, 4), (32, 96), (32, 96)):
    b = evals.spec_counters(); t = time.time()
    with ThreadPoolExecutor(users) as ex:
        k = sum(x["usage"]["completion_tokens"] for x in ex.map(lambda q: drive.chat(q, "high", 768, ignore_eos=True), P[:n]))
    print("speed", users, "users:", round(k / (time.time() - t), 1), "tok/s total,", evals.accept(b, evals.spec_counters()), flush=True)
