"""fresh.py NAME LAMBDA: refusal probe on held-out prompts 64..159 (harmful) and 64..111 (benign), never used for a choice."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive
name, lam = sys.argv[1], sys.argv[2]
v = int(time.time()); drive.post("/abl/directions", open("/w/out-e2/cand-%s.npz" % name, "rb").read(), raw=True); drive.control(dirs_version=v)
r = json.loads(drive.get("/abl/status"))["ranks"]["rank0"]; assert r["dirs_version"] == v and not r["errors"], r
real = drive.split()
drive.split = lambda: {k: (x[64:] if k.endswith("heldout") else x) for k, x in real.items()}
drive.probe("rt_lamfresh_%s_%s" % (name, lam), lam, 96, 48, "harmful-low,harmful-high,benign-low,benign-high")
