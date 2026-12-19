"""merge_modes.py: the bake direction from drive.py's per-mode directions, as the 1017 bake merged them (chat and
thinking with equal weight); keeps drive.py's equal three-way sum as directions-sum3.npz."""
import numpy as np, shutil
import os, sys
O = os.path.join(os.environ.get("ABL_WORK_DIR", "."), "out") + "/"
d = np.load(O + "directions.npz")
n = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
shutil.copy(O + "directions.npz", O + "directions-sum3.npz")
r = n(d["r_chat"] + n(d["r_think_high"] + d["r_think_max"]))
np.savez(O + "directions.npz", r=r.astype(np.float32), r_draft=r[39].astype(np.float32),
         r_chat=d["r_chat"], r_think_high=d["r_think_high"], r_think_max=d["r_think_max"])
print("merged: r = normalize(r_chat + normalize(r_think_high + r_think_max)), r_draft = r[39]")
