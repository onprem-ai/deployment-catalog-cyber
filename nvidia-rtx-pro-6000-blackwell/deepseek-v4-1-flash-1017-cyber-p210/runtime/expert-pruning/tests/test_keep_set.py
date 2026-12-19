import os, subprocess, sys, tempfile, json, torch
d = tempfile.mkdtemp(); g = torch.Generator().manual_seed(0)
for name in ("coding", "cyber"):
    one = torch.ones(384, dtype=torch.float64)
    st = {l: {"weight_sum": torch.rand(384, generator=g, dtype=torch.float64) ** 3, "counts": one, "weight_sq": one, "weight_max": one,
              "decode": {"weight_sum": torch.rand(384, generator=g, dtype=torch.float64) ** 3, "counts": one, "weight_sq": one, "weight_max": one}}
          for l in range(3)}
    torch.save(st, os.path.join(d, name + ".pt"))
out = os.path.join(d, "k.json")
p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "build_keep_set.py"), "--keep", "210",
    "--stats", "coding=%s/coding.pt#all:1" % d, "--stats", "cyber=%s/cyber.pt:0" % d, "--floor", "cyber=0.97", "--out", out], capture_output=True, text=True)
print(p.stdout, p.stderr[-500:])
k = json.load(open(out)); assert all(len(v) == 210 and len(set(v)) == 210 for v in k.values()) and set(k) == {"0", "1", "2"}
print("keep-set builder test OK")
