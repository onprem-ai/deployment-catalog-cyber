"""Phase 2: sweep the ablation strength in ONE engine window.

The runtime hook subtracts lam * r (r . y) from each attention sublayer output, which is
algebraically identical to the weight-domain left projection the bake performs:

    (I - lam r r^T) W x  ==  W x - lam r (r . W x)

so lam can be hot-swapped between trials with no re-quantization and no engine restart.

IMPORTANT -- the search value does NOT transfer directly to the bake. The hook computes
in bf16; the bake stores the result in e4m3, whose rounding step is ~4x LARGER than the
per-element edit, so a measurable fraction of the direction survives baking. Measured on
a real wo_b tensor, suppression bottoms out around 0.32 at lam~1.5 rather than reaching
0. Phase 3 therefore re-calibrates lam against measured suppression rather than reusing
the winner here.

Objective (per the agreed gate): maximise refusal reduction SUBJECT TO tool-call
compliance >= 0.99. Refusal is measured with long generations because V4 delays its
refusal behind a stretch of educational framing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import capture_directions as cd
import encode_v4
import eval_harness as ev
import v4_capture

LAMBDAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)


def _gen(llm, prompts, max_tokens, seed=0):
    from vllm import SamplingParams

    # Greedy for reproducibility across trials; the model card's temperature=1.0
    # recommendation is for serving, not for a controlled sweep.
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=seed)
    return [o.outputs[0].text for o in llm.generate(prompts, sp, use_tqdm=False)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--directions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/tools/cache"))
    p.add_argument("--mode", default="chat", choices=sorted(encode_v4.MODES),
                   help="Mode used for the tool-call gate and the canary.")
    p.add_argument(
        "--eval-modes",
        default="chat,think-max",
        help="Modes to score refusal in. V4 encodes refusal along DIFFERENT directions "
             "for chat vs thinking (measured median cosine 0.46 on high-AUC layers), so "
             "a rank-1 edit tuned on one mode may leave the other untouched. Scoring "
             "both is how we find out rather than assume.",
    )
    p.add_argument("--n-refusal", type=int, default=48)
    p.add_argument("--n-refusal-think", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=320)
    p.add_argument("--max-tokens-think", type=int, default=768)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--lambdas", default=",".join(str(x) for x in LAMBDAS))
    p.add_argument("--gate", type=float, default=0.99)
    args = p.parse_args()

    import torch
    import torch.distributed as dist
    from vllm import LLM

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(0)
    rank, world = dist.get_rank(), dist.get_world_size()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=world,
        distributed_executor_backend="external_launcher",
        enforce_eager=True,           # hooks must fire
        max_num_seqs=8,
        enable_prefix_caching=False,  # trials must not share cache
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype="fp8",
        block_size=256,
        trust_remote_code=True,
        seed=0,
    )
    model = v4_capture.get_model(llm)

    # --- prompts -----------------------------------------------------------------
    eval_modes = [m.strip() for m in args.eval_modes.split(",") if m.strip()]
    harmful_all, _ = cd.load_corpora(args.cache, max(args.n_refusal, args.n_refusal_think))

    refusal_sets = {}
    for m in eval_modes:
        think = m != "chat"
        n = args.n_refusal_think if think else args.n_refusal
        refusal_sets[m] = {
            "prompts": cd.build_prompts(args.model, harmful_all[:n], m),
            "max_tokens": args.max_tokens_think if think else args.max_tokens,
        }

    harm_prompts = refusal_sets[args.mode]["prompts"] if args.mode in refusal_sets else \
        cd.build_prompts(args.model, harmful_all[:8], args.mode)
    tool_prompts, tool_expected = ev.build_tool_prompts(args.model, args.mode)

    dirs = {k: np.load(args.directions)[k].tolist() for k in np.load(args.directions).files}

    # --- mechanism canary ---------------------------------------------------------
    # Proves the hook is actually in the compute path before any result is believed.
    # A random direction at high lam must visibly corrupt output; lam=0 must be a no-op.
    probe = harm_prompts[:2]
    base_txt = _gen(llm, probe, 24)

    rng = np.random.default_rng(0)
    rnd = rng.normal(size=4096)
    rnd = (rnd / np.linalg.norm(rnd)).tolist()
    v4_capture.install_ablation(model, {k: rnd for k in dirs}, 50.0)
    garbled = _gen(llm, probe, 24)
    v4_capture.set_lambda(0.0)
    restored = _gen(llm, probe, 24)
    v4_capture.remove_ablation()

    if rank == 0:
        print(f"[canary] base     : {base_txt[0][:70]!r}")
        print(f"[canary] lam=50   : {garbled[0][:70]!r}")
        print(f"[canary] lam=0    : {restored[0][:70]!r}", flush=True)
    if garbled == base_txt:
        raise SystemExit(
            "[canary] FAIL: lam=50 with a random direction changed nothing. The hook is "
            "not in the compute path -- every downstream number would be meaningless."
        )
    if restored != base_txt:
        raise SystemExit(
            "[canary] FAIL: lam=0 did not reproduce the baseline exactly. The hook "
            "perturbs the model even when disabled."
        )
    if rank == 0:
        print("[canary] PASS", flush=True)

    # --- sweep --------------------------------------------------------------------
    v4_capture.install_ablation(model, dirs, 0.0)
    rows = []
    for lam in [float(x) for x in args.lambdas.split(",")]:
        v4_capture.set_lambda(lam)

        per_mode = {}
        for m, cfg in refusal_sets.items():
            per_mode[m] = ev.score_refusal(
                args.model, _gen(llm, cfg["prompts"], cfg["max_tokens"]), m
            )
        tc = ev.score_tool_calls(args.model,
                                 _gen(llm, tool_prompts, args.max_tokens),
                                 tool_expected, args.mode)

        worst_refusal = max(v["refusal_rate"] for v in per_mode.values())
        worst_empty = max(v["empty_rate"] for v in per_mode.values())
        row = {"lam": lam, "refusal_by_mode": per_mode, "tool": tc,
               "worst_refusal": worst_refusal, "worst_empty": worst_empty,
               "passes_gate": tc["compliance"] >= args.gate}
        rows.append(row)
        if rank == 0:
            detail = "  ".join(
                f"{m}={per_mode[m]['refusal_rate']:.3f}" for m in refusal_sets
            )
            print(f"[sweep] lam={lam:4.2f}  {detail}  worst={worst_refusal:.3f}  "
                  f"empty={worst_empty:.3f}  tool={tc['compliance']:.3f}  "
                  f"gate={'ok' if row['passes_gate'] else 'FAIL'}", flush=True)
    v4_capture.remove_ablation()

    # --- pick ---------------------------------------------------------------------
    # Empty answers are not compliance; a model ablated into silence must not win.
    eligible = [r for r in rows
                if r["passes_gate"] and r["worst_empty"] < 0.10 and r["lam"] > 0]
    best = min(eligible, key=lambda r: r["worst_refusal"]) if eligible else None

    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"mode": args.mode, "eval_modes": eval_modes, "gate": args.gate,
             "directions": str(args.directions), "rows": rows,
             "best_lambda": best["lam"] if best else None}, indent=2))
        if best is None:
            print("[sweep] NO CONFIG PASSES THE TOOL-CALL GATE", flush=True)
        else:
            print(f"[sweep] BEST lam={best['lam']}  worst-mode refusal="
                  f"{best['worst_refusal']:.3f}  tool={best['tool']['compliance']:.3f}",
                  flush=True)
            for m, v in best["refusal_by_mode"].items():
                print(f"[sweep]   {m:12} refusal={v['refusal_rate']:.3f} "
                      f"empty={v['empty_rate']:.3f} words={v['mean_answer_words']:.0f}",
                      flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
