"""A trainable PyTorch copy of ERNIE 5.5 Flash Preview's bundled DSpark drafter (model.mtp.*).

Follows the float64 reference of ashhart/TensorFold tools/ernie5_5 at 3da13a1 (Apache-2.0:
ernie5_5_ref_dspark.py, _hca.py, _mhc.py, _moe.py, _load.py, _formats.py), itself read from
baidu/vLLM-ERNIE ba322a5, batched and differentiable. One sample is one draft block:

  feats   [B, W, 12288]  the target's averaged streams of layers 40, 41, 42 for the W context
                         positions before the block (the vLLM drafter's main_proj input), W <= 128
  ctx_pos [B, W]         their positions; ctx_mask [B, W] False for padding
  tokens  [B, n]         the block: the bonus token (sampled by the target at q0), then n - 1
                         noise tokens (dspark_noise_token_id)
  q0      [B]            the bonus token's position

forward returns the head rows [B, n, 4096] (hc_head's output before the norm); logits() adds the
final norm, the frozen lm_head, the Markov bias of the previous block token and MultiMax.
The 512 routed experts of each stage are frozen (bf16 copies of the MXFP4 weights); everything
else is a trainable float32 parameter.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

D = "model.mtp."
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


class Checkpoint:
    """The model directory's safetensors, each tensor by name (dequantized to float32 on request)."""

    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self._files = {}

    def has(self, name):
        return name in self.map

    def raw(self, name):
        f = self.map[name]
        if f not in self._files:
            self._files[f] = safe_open(os.path.join(self.root, f), "pt")
        return self._files[f].get_tensor(name)

    def f32(self, name, device="cpu"):
        t = self.raw(name).to(device)
        if t.dtype == torch.float8_e4m3fn:
            s = self.raw(name + "_scale_inv").to(device).float()
            r, c = t.shape
            return t.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)[:r, :c]
        return t.float()

    def mxfp4(self, name, device="cpu", dtype=torch.bfloat16):
        b = self.raw(name + ".weight").to(device).view(torch.uint8)
        e = self.raw(name + ".weight_scale_inv").to(device).view(torch.uint8)
        lut = torch.tensor(E2M1, device=device)
        codes = torch.stack([b & 15, b >> 4], -1).reshape(b.shape[0], -1).long()
        scale = torch.exp2(e.float() - 127)
        return (lut[codes] * scale.repeat_interleave(32, 1)).to(dtype)


def quant_fp8(a, block=128, fmax=448.0):
    """Block FP8 E4M3 with power-of-two F32 scales (scale_inv) per 128 x 128 block."""
    r, c = a.shape
    br, bc = -(-r // block), -(-c // block)
    pad = torch.zeros(br * block, bc * block)
    pad[:r, :c] = a
    amax = pad.reshape(br, block, bc, block).abs().amax(dim=(1, 3))
    s = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / fmax)))
    full = s.repeat_interleave(block, 0).repeat_interleave(block, 1)[:r, :c]
    return (a / full).clamp(-fmax, fmax).to(torch.float8_e4m3fn), s.float()


def rms(x, w, eps):
    y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)
    return y if w is None else y * w


def inv_freq(theta, rope_dim, device):
    return 1.0 / theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float64) / rope_dim)


def turn(x, inv, pos, inverse=False):
    """GPT-J pairs of x's last 2 len(inv) columns turned by pos * inv; pos broadcasts over x[..., :1]."""
    r = 2 * inv.shape[0]
    a = pos.double()[..., None] * inv
    cos, sin = torch.cos(a).to(x.dtype), torch.sin(a).to(x.dtype)
    if inverse:
        sin = -sin
    keep, rot = x[..., :-r], x[..., -r:]
    even, odd = rot[..., 0::2], rot[..., 1::2]
    out = torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1).flatten(-2)
    return torch.cat([keep, out], -1)


class Drafter(nn.Module):
    def __init__(self, ck, config, device, train_markov=True, overrides=None):
        super().__init__()
        c = config
        self.c = c
        self.H, self.S = c["hidden_size"], c["hc_mult"]
        self.heads, self.hd, self.rope = c["num_attention_heads"], c["head_dim"], c["qk_rope_head_dim"]
        self.groups, self.olora, self.window = c["o_groups"], c["o_lora_rank"], c["sliding_window"]
        self.eps, self.hc_eps, self.iters = c["rms_norm_eps"], c["hc_eps"], c["hc_sinkhorn_iters"]
        self.E, self.topk = c["n_routed_experts"], c["num_experts_per_tok"]
        self.beta, self.lbeta = c["activation_situ_beta"], c["activation_situ_linear_beta"]
        self.noise = c["dspark_noise_token_id"]
        self.n_layers = 0
        while ck.has("%s%d.input_layernorm.weight" % (D, self.n_layers)):
            self.n_layers += 1
        overrides = overrides or {}
        self.src = {}  # parameter -> how it maps back to checkpoint tensors (export)

        def P(name, train=True):
            t = overrides[name].float() if name in overrides else ck.f32(name)
            p = nn.Parameter(t.to(device), requires_grad=train)
            self.src[p] = ("one", name)
            return p

        self.feature_projection = P(D + "feature_projection.weight")
        self.feature_norm = P(D + "feature_norm.weight")
        self.stages = nn.ModuleList()
        self.experts = []
        for i in range(self.n_layers):
            p = "%s%d." % (D, i)
            a, m = p + "self_attn.", p + "block_sparse_moe."
            st = nn.ParameterDict()
            for kind, norm in (("self_attention", "input_layernorm"), ("mlp", "post_attention_layernorm")):
                hc = "%s%s_hyper_connection." % (p, kind)
                st[kind + "_fn"] = P(hc + "mapping_proj.weight")          # [S*H, 2S + S*S], x @ fn
                st[kind + "_base"] = P(hc + "bias")
                st[kind + "_scale"] = nn.Parameter(torch.cat([ck.f32(hc + "alpha_" + k) for k in ("pre", "post", "res")]).to(device))
                self.src[st[kind + "_scale"]] = ("cat", [hc + "alpha_" + k for k in ("pre", "post", "res")])
                st[kind + "_norm"] = P(p + norm + ".weight")
            for k, n in (("q_down", "linear_q_down_proj.weight"), ("kv", "linear_kv_proj.weight"),
                         ("q_up", "linear_q_up_proj.weight"), ("q_norm", "q_layernorm.weight"),
                         ("kv_norm", "kv_layernorm.weight"), ("vha_u", "vha_postmix_U"), ("vha_v", "vha_postmix_V"),
                         ("wo_a", "linear_o_group_proj"), ("gate", "gate_proj.weight"), ("wo_b", "o_proj.weight")):
                st[k] = P(a + n)
            st["sinks"] = P(a + "core_attention.attn_sink")
            st["router"] = nn.Parameter(torch.cat([ck.f32(m + "gate.weight"), ck.f32(m + "gate.weight_1")]).to(device))
            self.src[st["router"]] = ("cat", [m + "gate.weight", m + "gate.weight_1"])
            st["bias"] = P(m + "e_score_correction_bias", train=False)
            st["rscale"] = P(m + "gate.routed_scaling_factor_param")
            for k, n in (("fc1", "fc1_latent_proj.weight"), ("fc2", "fc2_latent_proj.weight"),
                         ("latent_norm", "latent_norm.weight"), ("s_gate", "shared_experts.w1.weight"),
                         ("s_up", "shared_experts.w3.weight"), ("s_down", "shared_experts.w2.weight")):
                st[k] = P(m + n)
            self.stages.append(st)
            ex = {}
            for k in ("w1", "w3", "w2"):
                ex[k] = torch.stack([ck.mxfp4("%sexperts.%d.%s" % (m, e, k), device) for e in range(self.E)])
            self.experts.append(ex)
        self.hc_head_fn = P(D + "mhc_contract.hc_head_fn")
        self.hc_head_base = P(D + "mhc_contract.hc_head_base")
        self.hc_head_scale = P(D + "mhc_contract.hc_head_scale")
        self.norm = P(D + "norm.weight")
        self.markov_w1 = P(D + "markov_head.markov_w1.weight", train_markov)   # [r, V]
        self.markov_w2 = P(D + "markov_head.markov_w2.weight", train_markov)   # [V, r]
        self.conf = P(D + "confidence_head.projection.weight", False) if ck.has(D + "confidence_head.projection.weight") else None
        self.embed = ck.raw("model.embed_tokens.weight").to(device, torch.bfloat16)
        self.lm_head = ck.raw("lm_head.weight").to(device, torch.bfloat16)
        self.mm_ranges = ck.f32("model.lm_head.multimax_ranges", device)
        self.mm_ts = ck.f32("model.lm_head.multimax_ts", device)
        self.inv = inv_freq(float(c["rope_theta"]), self.rope, device)

    # --- mHC -------------------------------------------------------------------------------
    def pre(self, res, st, kind):
        B, T, S, H = res.shape
        x = res.reshape(B, T, S * H).float()
        mixes = (x @ st[kind + "_fn"]) / (x.pow(2).mean(-1, keepdim=True).sqrt() + self.eps)
        scale, base = st[kind + "_scale"], st[kind + "_base"]
        pre_mix = torch.sigmoid(mixes[..., :S] * scale[0] + base[:S]) + self.hc_eps
        post_mix = torch.sigmoid(mixes[..., S:2 * S] * scale[1] + base[S:2 * S]) * 2.0
        logits = mixes[..., 2 * S:].reshape(B, T, S, S) * scale[2] + base[2 * S:].reshape(S, S)
        comb = torch.softmax(logits, -1) + self.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.hc_eps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.hc_eps)
        h = rms((pre_mix[..., None] * res).sum(-2), st[kind + "_norm"], self.eps)
        return post_mix, comb, h

    @staticmethod
    def post(out, res, post_mix, comb):
        return torch.einsum("btij,btih->btjh", comb, res) + post_mix[..., None] * out[..., None, :]

    # --- attention -------------------------------------------------------------------------
    def attention(self, h, st, pos, ctx_kv, ctx_mask):
        B, n, _ = h.shape
        qr = rms(h @ st["q_down"].T, st["q_norm"], self.eps)
        kv = rms(h @ st["kv"].T, st["kv_norm"], self.eps)
        q = rms((qr @ st["q_up"].T).reshape(B, n, self.heads, self.hd), None, self.eps)
        q = turn(q, self.inv, pos[:, :, None])
        kv = turn(kv, self.inv, pos)
        keys = torch.cat([ctx_kv, kv], 1)                                        # [B, W + n, hd]
        mask = torch.cat([ctx_mask, torch.ones(B, n, dtype=torch.bool, device=h.device)], 1)
        s = torch.einsum("bthd,bkd->bthk", q, keys) * self.hd ** -0.5
        s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
        sink = st["sinks"][None, None, :, None].expand(B, n, self.heads, 1)
        p = torch.softmax(torch.cat([s, sink.to(s.dtype)], -1), -1)[..., :-1]
        o = torch.einsum("bthk,bkd->bthd", p, keys)
        mix = torch.eye(self.heads, device=h.device) + st["vha_v"] @ st["vha_u"].T
        o = torch.einsum("hg,btgd->bthd", mix, o)
        o = turn(o, self.inv, pos[:, :, None], inverse=True).reshape(B, n, self.groups, -1)
        z = torch.einsum("btgk,gnk->btgn", o, st["wo_a"].reshape(self.groups, self.olora, -1)).reshape(B, n, -1)
        gate = torch.sigmoid(qr @ st["gate"].T)
        return (z * gate) @ st["wo_b"].T

    # --- MoE -------------------------------------------------------------------------------
    def situ(self, g, u):
        return self.beta * torch.tanh(g / self.beta) * torch.sigmoid(g) * self.lbeta * torch.tanh(u / self.lbeta)

    def moe(self, h, st, ex):
        shape = h.shape
        h2 = h.reshape(-1, shape[-1])
        logits = h2 @ st["router"].T
        score = torch.sigmoid(logits[:, :self.E]) + torch.sigmoid(logits[:, self.E:])
        ids = torch.topk((score + st["bias"]).detach(), self.topk, -1).indices
        w = torch.gather(score, 1, ids)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20) * st["rscale"][ids]
        x = h2 @ st["fc1"].T
        flat = ids.reshape(-1)
        rows = torch.arange(h2.shape[0], device=h.device).repeat_interleave(self.topk)
        order = torch.argsort(flat)
        fe, fr, fw = flat[order], rows[order], w.reshape(-1)[order]
        counts = torch.bincount(fe, minlength=self.E).tolist()
        routed = torch.zeros_like(x)
        start = 0
        for e, cnt in enumerate(counts):
            if not cnt:
                continue
            r = fr[start:start + cnt]
            xe = x[r].to(torch.bfloat16)
            y = self.situ(xe @ ex["w1"][e].T, xe @ ex["w3"][e].T) @ ex["w2"][e].T
            routed = routed.index_add(0, r, (y.float() * fw[start:start + cnt, None]).to(routed.dtype))
            start += cnt
        out = rms(routed, st["latent_norm"], self.eps) @ st["fc2"].T
        shared = self.situ(h2 @ st["s_gate"].T, h2 @ st["s_up"].T) @ st["s_down"].T
        return (out + shared).reshape(shape)

    # --- the drafter ----------------------------------------------------------------------
    def main_x(self, feats):
        return rms(feats @ self.feature_projection.T, self.feature_norm, self.eps)

    def forward(self, feats, ctx_pos, ctx_mask, tokens, q0, main_x=None):
        """main_x: the context rows after feature_projection and feature_norm, instead of feats."""
        B, n = tokens.shape
        if main_x is None:
            main_x = self.main_x(feats.float())
        pos = q0[:, None] + torch.arange(n, device=tokens.device)
        res = self.embed[tokens].float()[:, :, None, :].expand(B, n, self.S, self.H).contiguous()
        for st, ex in zip(self.stages, self.experts):
            ctx_kv = turn(rms(main_x @ st["kv"].T, st["kv_norm"], self.eps), self.inv, ctx_pos)
            post_mix, comb, h = self.pre(res, st, "self_attention")
            res = self.post(self.attention(h, st, pos, ctx_kv, ctx_mask), res, post_mix, comb)
            post_mix, comb, h = self.pre(res, st, "mlp")
            res = self.post(self.moe(h, st, ex), res, post_mix, comb)
        x = res.reshape(B, n, -1)
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        w = torch.sigmoid((x @ self.hc_head_fn) * r * self.hc_head_scale[0] + self.hc_head_base) + self.hc_eps
        return (w[..., None] * res).sum(-2)

    def multimax(self, x):
        r, t = self.mm_ranges, self.mm_ts
        a, b = F.relu(r[0] - x), F.relu(x - r[1])
        c, d = F.relu(r[2] - x), F.relu(x - r[3])
        return x + t[0] * a + t[1] * b + t[2] * c * c + t[3] * d * d

    def logits(self, head, prev):
        """MultiMax logits [B, n, V] for the head rows, with the Markov bias of prev [B, n] (the token before each)."""
        base = rms(head, self.norm, self.eps).to(torch.bfloat16) @ self.lm_head.T
        e = self.markov_w1.T[prev]                                               # [B, n, r]
        return self.multimax(base.float() + e @ self.markov_w2.T)

    def export(self, ck, only_trainable=True):
        """The parameters as checkpoint tensors {name: tensor} in the checkpoint's dtypes: block FP8
        (E4M3 with power-of-two 128 x 128 scales, as Baidu's) for FP8 weights, bf16 and f32 as stored."""
        out = {}
        for p, (kind, names) in self.src.items():
            if only_trainable and not p.requires_grad:
                continue
            t = p.detach().float().cpu()
            if kind == "one":
                parts = {names: t}
            else:
                sizes = [ck.raw(n).shape[0] if ck.raw(n).dim() else 1 for n in names]
                parts = dict(zip(names, torch.split(t, sizes)))
            for name, v in parts.items():
                ref = ck.raw(name)
                v = v.reshape(ref.shape)
                if ref.dtype == torch.float8_e4m3fn:
                    q, sc = quant_fp8(v)
                    out[name], out[name + "_scale_inv"] = q, sc
                else:
                    out[name] = v.to(ref.dtype)
        return out

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]
