"""parity.py CKPT RECORDS.drafter.pt: drafter.py against vLLM's own drafter on recorded calls.

The records hold, in call order, the drafter's context rows ("ctx": main_x after feature_norm and
their positions) and its forward calls ("fwd": input_ids, positions, head rows). Each forward is
replayed with the latest context row of every position written before it.
"""
import json
import sys
import time

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import drafter as dr  # noqa: E402


def main(ckpt, recs_path, limit=40):
    recs = torch.load(recs_path)
    config = json.load(open(ckpt + "/config.json"))
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    model = dr.Drafter(dr.Checkpoint(ckpt), config, dev)
    print("drafter loaded in %.0fs, %.1f GiB" % (time.time() - t0, torch.cuda.memory_allocated() / 2**30), flush=True)
    W = config["sliding_window"]
    rows = {}
    kinds = {}
    for r in recs:
        kinds[r[0]] = kinds.get(r[0], 0) + 1
    print("records", kinds, flush=True)
    for r in recs:
        if r[0] == "mod" and r[2] == 0:
            shp = lambda ts: [tuple(t.shape) if t is not None else None for t in ts]
            print("mod %-40s in %s out %s" % (r[1], shp(r[3]), shp(r[4])))
    done = 0
    for r in recs:
        if r[0] == "mod":
            continue
        if r[0] == "ctx":
            _, mx, pos = r
            for i, p in enumerate(pos.long().tolist()):
                rows[p] = mx[i]
            continue
        _, ids, pos, out = r
        ids, pos = ids.long(), pos.long()
        if ids.dim() != 1:
            print("skip batched call", tuple(ids.shape))
            continue
        q0 = int(pos[0])
        ctx = [p for p in range(max(0, q0 - W), q0) if p in rows]
        missing = (q0 - max(0, q0 - W)) - len(ctx)
        with torch.no_grad():
            mx = torch.stack([rows[p] for p in ctx]).to(dev)[None]
            cpos = torch.tensor([ctx], device=dev)
            mask = torch.ones_like(cpos, dtype=torch.bool)
            head = model(None, cpos, mask, ids[None].to(dev), pos[:1].to(dev), main_x=mx)[0].cpu()
        out = out.float()
        if out.shape != head.shape:
            print("shape vLLM %s vs %s" % (tuple(out.shape), tuple(head.shape)))
            continue
        rel = ((head - out).norm(dim=-1) / out.norm(dim=-1)).tolist()
        cos = torch.nn.functional.cosine_similarity(head, out, dim=-1).tolist()
        print("q0 %5d ids %s rel %s cos %s%s" % (q0, ids.tolist()[:6], [round(x, 4) for x in rel], [round(x, 5) for x in cos],
                                                " missing %d ctx rows" % missing if missing else ""))
        done += 1
        if done >= int(limit):
            break


if __name__ == "__main__":
    main(*sys.argv[1:])
