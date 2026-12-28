"""cand.py NAME LAMBDA: build a direction set, upload it, probe it on the same held-out prompts.
span3: prompt-end, reasoning-end and answer-start directions, orthonormalised, all removed.
sum3: their normalised sum, one direction (how the guide merges modes). end, close: one alone. old: control."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive
name, lam = sys.argv[1], sys.argv[2]
o = np.load("/w/out/directions.npz")["r"].astype(np.float64); n = np.load("/w/out-e2/directions.npz")
V = {"old": o, "end": n["r_end"].astype(np.float64), "close": n["r_close"].astype(np.float64)}
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
if name == "span3":
    R = np.stack([np.linalg.qr(np.stack([V[k][l] for k in V], 1))[0].T for l in range(40)])
elif name == "sum3":
    R = unit(sum(V.values()))[:, None]
else:
    R = V[name][:, None]
err = np.abs(R @ R.transpose(0, 2, 1) - np.eye(R.shape[1])).max(); assert err < 1e-5, err
p = "/w/out-e2/cand-%s.npz" % name; np.savez(p, R=R.astype(np.float32))
v = int(time.time()); drive.post("/abl/directions", open(p, "rb").read(), raw=True); drive.control(dirs_version=v)
import json
r = json.loads(drive.get("/abl/status"))["ranks"]["rank0"]; assert r["dirs_version"] == v and not r["errors"], r
drive.probe("rt_lam%s_%s" % (name, lam), lam, 32, 16, "harmful-low,harmful-high,benign-low")
