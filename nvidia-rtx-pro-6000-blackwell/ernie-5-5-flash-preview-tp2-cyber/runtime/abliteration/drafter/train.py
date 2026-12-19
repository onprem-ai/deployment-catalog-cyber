"""train.py CKPT OVERLAY_IN FEATCAP_DIR LABEL SEQS_JSONL META_JSON OUT_DIR [key=value ...]

Fine-tunes ERNIE 5.5's DSpark drafter (drafter.py) for an edited target, from the target's own
answers: FEATCAP_DIR/LABEL-bNNN.npy hold the drafter's input rows (main_proj input, one per token)
of the sequences in SEQS_JSONL as the target engine saw them (featdata.py cap), META_JSON their
lengths per batch. A sample is one draft block: an anchor q0 inside an answer, the up to 128 rows
before it as context, the token at q0 as the bonus, n = 4 next tokens as labels. Loss: cross-
entropy of the MultiMax logits (Markov bias from the true previous token) with position weights
exp(-k / 4). The drafter starts from OVERLAY_IN's drafter tensors (model.mtp.*) over Baidu's.

Held out: the last batch. Metric: greedy expected accepted length, sum over k of the product of
the first k positions' top-1 hits (the exact greedy acceptance on these tokens), as tokens per
step = 1 + that. Writes OUT_DIR/train_log.jsonl, OUT_DIR/state.pt (trainable state) and, at the
end, OUT_DIR/abliterated-o_proj.safetensors (OVERLAY_IN with the trained drafter tensors).
"""
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drafter as dr  # noqa: E402

DEFAULTS = dict(steps=4000, batch=32, lr=2e-5, lr_fp=1e-4, warmup=100, n=4, gamma=4.0, eval_every=500,
                eval_samples=1024, seed=1218, clip=1.0, train_markov=1)


def overlay_drafter(path, ck):
    """OVERLAY_IN's model.mtp.* tensors, dequantized to float32 by name (the drafter's overrides)."""
    t = load_file(path)
    out = {}
    for k, v in t.items():
        if not k.startswith("model.mtp.") or k.endswith("_scale_inv"):
            continue
        if v.dtype == torch.float8_e4m3fn:
            s = t[k + "_scale_inv"].float()
            r, c = v.shape
            out[k] = v.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)[:r, :c]
        else:
            out[k] = v.float()
    return out


class Data:
    def __init__(self, featcap, label, seqs, meta, n, W):
        self.seqs = [json.loads(l) for l in open(seqs)]
        meta = json.load(open(meta))
        self.n, self.W = n, W
        self.files, self.items = [], []  # items: (file index, row offset, sequence index)
        si = 0
        for fi, m in enumerate(meta):
            path = os.path.join(featcap, m["name"].replace("base-", label + "-").replace("abl-", label + "-") + ".npy")
            self.files.append(np.load(path, mmap_mode="r"))
            off = 0
            for L in m["lens"]:
                s = self.seqs[si]
                assert len(s["prompt_ids"]) + len(s["out_ids"]) == L, (si, L)
                self.items.append((fi, off, si))
                off += L
                si += 1
            assert off == self.files[-1].shape[0], (path, off, self.files[-1].shape)
        held = len(meta) - 1
        self.train = self.anchors([i for i in self.items if i[0] != held])
        self.held = self.anchors([i for i in self.items if i[0] == held])

    def anchors(self, items):
        out = []
        for fi, off, si in items:
            s = self.seqs[si]
            P, L = len(s["prompt_ids"]), len(s["prompt_ids"]) + len(s["out_ids"])
            for q0 in range(P, L - self.n):
                out.append((fi, off, si, q0))
        return out

    def batch(self, anchors, device, noise):
        B, W, n = len(anchors), self.W, self.n
        feats = np.zeros((B, W, self.files[0].shape[1]), dtype=np.float16)
        cpos = np.zeros((B, W), dtype=np.int64)
        mask = np.zeros((B, W), dtype=bool)
        toks = np.full((B, n), noise, dtype=np.int64)
        labels = np.zeros((B, n), dtype=np.int64)
        prev = np.zeros((B, n), dtype=np.int64)
        q0s = np.zeros(B, dtype=np.int64)
        for b, (fi, off, si, q0) in enumerate(anchors):
            s = self.seqs[si]
            ids = s["prompt_ids"] + s["out_ids"]
            lo = max(0, q0 - W)
            k = q0 - lo
            feats[b, W - k:] = self.files[fi][off + lo:off + q0]
            cpos[b, W - k:] = np.arange(lo, q0)
            mask[b, W - k:] = True
            toks[b, 0] = ids[q0]
            labels[b] = ids[q0 + 1:q0 + 1 + n]
            prev[b] = ids[q0:q0 + n]
            q0s[b] = q0
        t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
        return t(feats), t(cpos), t(mask), t(toks), t(q0s), t(labels), t(prev)


def step_loss(model, batch, weights):
    feats, cpos, mask, toks, q0, labels, prev = batch
    head = model(feats, cpos, mask, toks, q0)
    logits = model.logits(head, prev)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="none")
    ce = ce.reshape(labels.shape)
    hits = (logits.argmax(-1) == labels).float()
    return (ce * weights).sum(1).mean() / weights.sum(), ce.detach(), hits


def evaluate(model, data, device, noise, weights, samples, batch, seed):
    rnd = random.Random(seed)
    anchors = rnd.sample(data.held, min(samples, len(data.held)))
    hits, ces = [], []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(anchors), batch):
            _, ce, h = step_loss(model, data.batch(anchors[i:i + batch], device, noise), weights)
            hits.append(h.cpu())
            ces.append(ce.cpu())
    model.train()
    h, c = torch.cat(hits), torch.cat(ces)
    chain = torch.cumprod(h, 1).sum(1).mean().item()
    return {"top1_per_pos": [round(x, 4) for x in h.mean(0).tolist()], "ce_per_pos": [round(x, 4) for x in c.mean(0).tolist()],
            "tokens_per_step": round(1 + chain, 4)}


def main(ckpt, overlay_in, featcap, label, seqs, meta, out, *kv):
    cfg = dict(DEFAULTS)
    for x in kv:
        k, v = x.split("=", 1)
        cfg[k] = type(DEFAULTS[k])(v)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    config = json.load(open(os.path.join(ckpt, "config.json")))
    ck = dr.Checkpoint(ckpt)
    t0 = time.time()
    model = dr.Drafter(ck, config, dev, train_markov=bool(cfg["train_markov"]),
                       overrides=overlay_drafter(os.path.join(overlay_in, "abliterated-o_proj.safetensors"), ck))
    data = Data(featcap, label, seqs, meta, cfg["n"], config["sliding_window"])
    noise = config["dspark_noise_token_id"]
    weights = torch.exp(-torch.arange(cfg["n"], device=dev) / cfg["gamma"])
    fp = [model.feature_projection]
    rest = [p for p in model.trainable() if p is not model.feature_projection]
    n_params = sum(p.numel() for p in model.trainable())
    opt = torch.optim.AdamW([{"params": fp, "lr": cfg["lr_fp"]}, {"params": rest, "lr": cfg["lr"]}], weight_decay=0.0, betas=(0.9, 0.98))
    base_lrs = [g["lr"] for g in opt.param_groups]
    log = open(os.path.join(out, "train_log.jsonl"), "a")

    def emit(d):
        d["time"] = round(time.time() - t0, 1)
        print(json.dumps(d), flush=True)
        log.write(json.dumps(d) + "\n")
        log.flush()
    emit({"event": "start", "cfg": cfg, "trainable_params": n_params, "train_anchors": len(data.train),
          "held_anchors": len(data.held), "gpu_gib": round(torch.cuda.memory_allocated() / 2**30, 1)})
    emit({"event": "eval", "step": 0, **evaluate(model, data, dev, noise, weights, cfg["eval_samples"], cfg["batch"], 1)})
    rnd = random.Random(cfg["seed"])
    for step in range(1, cfg["steps"] + 1):
        f = min(1.0, step / cfg["warmup"]) * 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
        batch = data.batch(rnd.sample(data.train, cfg["batch"]), dev, noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, ce, hits = step_loss(model, batch, weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.trainable(), cfg["clip"])
        opt.step()
        if step % 50 == 0:
            emit({"event": "train", "step": step, "loss": round(loss.item(), 4), "grad_norm": round(float(gn), 3),
                  "top1": [round(x, 3) for x in hits.mean(0).tolist()], "lr": opt.param_groups[1]["lr"]})
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            emit({"event": "eval", "step": step, **evaluate(model, data, dev, noise, weights, cfg["eval_samples"], cfg["batch"], 1)})
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, os.path.join(out, "state.pt"))
    tensors = load_file(os.path.join(overlay_in, "abliterated-o_proj.safetensors"))
    new = model.export(ck)
    tensors.update(new)
    save_file(tensors, os.path.join(out, "abliterated-o_proj.safetensors"), metadata={"format": "pt"})
    n_mtp = sum(1 for k in tensors if k.startswith("model.mtp."))
    emit({"event": "export", "tensors": len(tensors), "mtp_tensors": n_mtp, "exported": len(new)})


if __name__ == "__main__":
    main(*sys.argv[1:])
