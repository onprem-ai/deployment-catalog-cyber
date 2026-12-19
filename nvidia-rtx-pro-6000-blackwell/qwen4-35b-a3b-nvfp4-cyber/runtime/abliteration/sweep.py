"""sweep.py LAMBDAS [GSM8K_N]: on a runtime engine, upload out/directions.npz, then per lambda
(comma list) the held-out refusal probe (harmful chat and think-high n=32, benign chat n=16)
and the first GSM8K_N (50) GSM8K problems. Labels rt_lam<lambda>."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drive  # noqa: E402
import evals  # noqa: E402

drive.upload_directions(1)
for lam in sys.argv[1].split(","):
    drive.probe("rt_lam%s" % lam, lam, n=32, n_benign=16)
    evals.gsm8k("rt_lam%s" % lam, int(sys.argv[2]) if len(sys.argv) > 2 else 50)
