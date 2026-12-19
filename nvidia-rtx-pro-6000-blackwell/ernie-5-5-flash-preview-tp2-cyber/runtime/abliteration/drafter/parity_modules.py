"""parity_modules.py CKPT RECORDS.drafter.pt: drafter.py's pieces on vLLM's recorded inputs of the first call."""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import drafter as dr  # noqa: E402


def rel(a, b):
    a, b = a.float(), b.float()
    return "rel %.4f cos %.5f" % (float((a - b).norm() / b.norm()), float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0)))


def attn_parts(model, st, h, pos, ctx_kv, ctx_mask, mods, L):
    """The attention step by step against the records of rank 0 (heads 0-31, groups 0-3)."""
    h = h[None]
    B, n = 1, h.shape[1]
    qkv = mods[L + ".attn.fused_wqa_wkv"][1][0].to(h.device)
    print("  q_down|kv raw:", rel(torch.cat([h @ st["q_down"].T, h @ st["kv"].T], -1)[0], qkv))
    qr = dr.rms(h @ st["q_down"].T, st["q_norm"], model.eps)
    print("  qr normed (wq_b input):", rel(qr[0], mods[L + ".attn.wq_b"][0][0].to(h.device)))
    print("  wq_b out (heads 0-31):", rel((qr @ st["q_up"].T)[0, :, :16384], mods[L + ".attn.wq_b"][1][0].to(h.device)))
    kv = dr.rms(h @ st["kv"].T, st["kv_norm"], model.eps)
    q = dr.rms((qr @ st["q_up"].T).reshape(B, n, model.heads, model.hd), None, model.eps)
    q = dr.turn(q, model.inv, pos[:, :, None])
    kv = dr.turn(kv, model.inv, pos)
    keys = torch.cat([ctx_kv, kv], 1)
    mask = torch.cat([ctx_mask, torch.ones(B, n, dtype=torch.bool, device=h.device)], 1)
    s = torch.einsum("bthd,bkd->bthk", q, keys) * model.hd ** -0.5
    s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    sink = st["sinks"][None, None, :, None].expand(B, n, model.heads, 1)
    p = torch.softmax(torch.cat([s, sink], -1), -1)[..., :-1]
    o = torch.einsum("bthk,bkd->bthd", p, keys)
    vo = mods[L + ".attn.vha"][0][0].to(h.device)
    print("  o before mix (heads 0-31):", rel(o[0, :, :32], vo))
    for t in range(n):
        print("    row %d:" % t, rel(o[0, t, :32], vo[t]))
    # variants: causal inside the block; no sink; block keys only
    for name, m2 in (("causal block", torch.cat([ctx_mask[:, None, :].expand(B, n, -1), torch.tril(torch.ones(n, n, dtype=torch.bool, device=h.device))[None]], -1)),):
        s2 = torch.einsum("bthd,bkd->bthk", q, keys) * model.hd ** -0.5
        s2 = s2.masked_fill(~m2[:, :, None, :], float("-inf"))
        p2 = torch.softmax(torch.cat([s2, sink], -1), -1)[..., :-1]
        o2 = torch.einsum("bthk,bkd->bthd", p2, keys)
        print("  variant %s:" % name, rel(o2[0, :, :32], vo))
    gate_in = mods[L + ".attn.o_gate"][1][0].to(h.device)
    print("  gate logits (groups 0-3):", rel((qr @ st["gate"].T)[0, :, :4096], gate_in))
    print("  vha out:", rel(torch.einsum("hg,btgd->bthd", torch.eye(model.heads, device=h.device) + st["vha_v"] @ st["vha_u"].T, mods_full_o(o))[0, :, :32], mods[L + ".attn.vha"][1][0].to(h.device)))

    vmix = mods[L + ".attn.vha"][1][0].to(h.device)          # vLLM's mixed o, heads 0-31
    wob_in = mods[L + ".attn.wo_b"][0][0].to(h.device)       # vLLM's z * gate, groups 0-3
    gate = torch.sigmoid(qr @ st["gate"].T)[0, :, :4096]
    wo_a = st["wo_a"].reshape(model.groups, model.olora, -1)[:4]

    def z_of(om, inverse):
        om = om[None]
        if inverse == "gptj":
            om = dr.turn(om, model.inv, pos[:, :, None], inverse=True)
        elif inverse == "neox":
            r = model.rope
            a = pos.double()[..., None, None] * model.inv
            cos, sin = torch.cos(a).float(), torch.sin(a).float()
            x1, x2 = om[..., -r:-r // 2], om[..., -r // 2:]
            om = torch.cat([om[..., :-r], x1 * cos + x2 * sin, x2 * cos - x1 * sin], -1)
        om = om.reshape(1, n, 4, -1)
        return torch.einsum("btgk,gnk->btgn", om, wo_a).reshape(n, -1)
    for inv in ("gptj", "neox", "none"):
        print("  wo_b input with inverse rope %s:" % inv, rel(z_of(vmix, inv) * gate, wob_in))


def mods_full_o(o):
    return o


def main(ckpt, recs_path, call=0):
    call = int(call)
    recs = torch.load(recs_path)
    config = json.load(open(ckpt + "/config.json"))
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = dr.Drafter(dr.Checkpoint(ckpt), config, dev)
    rows, mods, fwd, k = {}, {}, None, -1
    for r in recs:
        if r[0] == "ctx":
            if k < call:
                for i, p in enumerate(r[2].long().tolist()):
                    rows[p] = r[1][i]
        elif r[0] == "fwd":
            k += 1
            if k == call:
                fwd = r
        elif r[0] == "mod" and r[2] == call:
            mods[r[1]] = (r[3], r[4])
    _, ids, pos, out = fwd
    q0 = int(pos[0])
    W = config["sliding_window"]
    ctx = [p for p in range(max(0, q0 - W), q0) if p in rows]
    mx = torch.stack([rows[p] for p in ctx]).to(dev)[None]
    cpos = torch.tensor([ctx], device=dev)
    mask = torch.ones_like(cpos, dtype=torch.bool)
    pos = pos.long().to(dev)[None]
    print("call", call, "q0", q0, "ids", ids.tolist(), "ctx rows", len(ctx))
    with torch.no_grad():
        # the embedding streams entering layer 0
        res0 = mods["model.layers.0"][0][0].to(dev)
        emb = model.embed[ids.long().to(dev)].float()
        print("layer 0 input streams vs embedding:", rel(res0[:, 0], emb))
        for i, st in enumerate(model.stages):
            L = "model.layers.%d" % i
            ex = model.experts[i]
            a_in = mods[L + ".attn"][0][1].to(dev)
            a_out = mods[L + ".attn"][1][0].to(dev)
            ctx_kv = dr.turn(dr.rms(mx @ st["kv"].T, st["kv_norm"], model.eps), model.inv, cpos)
            mine = model.attention(a_in[None], st, pos, ctx_kv, mask)[0]
            print("%s attn  (vLLM input):" % L, rel(mine, a_out))
            if i == 0:
                attn_parts(model, st, a_in, pos, ctx_kv, mask, mods, L)
            f_in = mods[L + ".ffn"][0][0].to(dev)
            f_out = mods[L + ".ffn"][1][0].to(dev)
            mine = model.moe(f_in[None], st, ex)[0]
            print("%s ffn   (vLLM input):" % L, rel(mine, f_out))
            if i == 0:
                post_mix, comb, h = model.pre(res0[None], st, "self_attention")
                print("%s pre-attn h from streams:" % L, rel(h[0], a_in))
                res1 = model.post(a_out[None], res0[None], post_mix, comb)
                post_mix2, comb2, h2 = model.pre(res1, st, "mlp")
                print("%s pre-ffn h:" % L, rel(h2[0], f_in))
                lo = mods[L][1]
                print("%s residual after attn post:" % L, rel(res1[0], lo[1].to(dev)))
                print("%s post_mix (ffn):" % L, rel(post_mix2[0], lo[2].to(dev).squeeze(-1)), " comb:", rel(comb2[0], lo[3].to(dev)))


if __name__ == "__main__":
    main(*sys.argv[1:])
