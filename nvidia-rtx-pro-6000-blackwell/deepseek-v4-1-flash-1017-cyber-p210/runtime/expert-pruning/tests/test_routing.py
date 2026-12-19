"""Unit test of the routing counter against a direct computation (CPU torch)."""
import os, sys, tempfile, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "deepseek-v4-1-flash-1017-cyber", "runtime", "abliteration", "container-files"))
os.environ["ABL_WORK"] = tempfile.mkdtemp(); os.environ["ABL_ROUTING"] = "1"
import torch, torch.nn as nn, torch.nn.functional as F
import abl41
torch.manual_seed(0)
E, K, T = 16, 3, 10
class Gate(nn.Module):
    def __init__(self):
        super().__init__(); self.e_score_correction_bias = nn.Parameter(torch.randn(E) * 0.1, requires_grad=False)
    def forward(self, logits): return logits
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.gate = Gate()
        self.topk = types.SimpleNamespace(topk_config=types.SimpleNamespace(top_k=K, renormalize=True, scoring_func="sqrtsoftplus", use_grouped_topk=False))
class L(nn.Module):
    def __init__(self): super().__init__(); self.mlp = MLP()
class M(nn.Module):
    def __init__(self): super().__init__(); self.layers = nn.ModuleList([L() for _ in range(2)])
m = M(); rt = abl41.RUNTIME; rt.rank = 0
rt._attach_routing(m); assert len(rt.routing) == 2
rt._set_routing("s1")
logits = torch.randn(T, E)
m.layers[0].mlp.gate(logits)
s = F.softplus(logits).sqrt(); ids = torch.topk(s + m.layers[0].mlp.gate.e_score_correction_bias.detach(), K).indices
w = s.gather(1, ids); w = w / w.sum(-1, keepdim=True)
exp_c = torch.zeros(E, dtype=torch.float64); exp_w = torch.zeros(E, dtype=torch.float64)
for i in range(T):
    for j in range(K): exp_c[ids[i, j]] += 1; exp_w[ids[i, j]] += float(w[i, j])
b = dict(rt.routing)[0]["prompt"]
assert torch.allclose(b["counts"], exp_c), (b["counts"], exp_c)
assert torch.allclose(b["weight_sum"], exp_w, atol=1e-6)
assert float(b["counts"].sum()) == T * K
rt._set_routing("")   # flushes s1
out = torch.load(os.path.join(os.environ["ABL_WORK"], "rank0", "routing-s1.pt"))
assert torch.allclose(out[0]["counts"], exp_c) and float(out[1]["counts"].sum()) == 0 and float(out[0]["decode"]["counts"].sum()) == 0
m.layers[0].mlp.gate(logits)   # disarmed: no counting
assert float(dict(rt.routing)[0]["prompt"]["counts"].sum()) == 0
print("routing counter test OK")
