"""Phase 4: validate a baked checkpoint with no hooks installed.

Loads the abliterated model exactly as it would be served and measures:
  * refusal rate in every reasoning mode (long generations, to catch V4's delayed refusal)
  * tool-call compliance -- THE HARD GATE, must be >= 0.99
  * empty-answer rate, so a model ablated into silence cannot pass as compliant

Run the same script against the base checkpoint to get the paired baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import capture_directions as cd
import encode_v4
import eval_harness as ev


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/tools/cache"))
    p.add_argument("--corpus-model", default=None,
                   help="Directory holding encoding_dsv4.py; defaults to --model. Set "
                        "this when the served checkpoint is an overlay dir.")
    p.add_argument("--modes", default="chat,think-high,think-max")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--n-think", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=320)
    p.add_argument("--max-tokens-think", type=int, default=768)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--gate", type=float, default=0.99)
    args = p.parse_args()

    enc_dir = args.corpus_model or args.model

    import torch
    import torch.distributed as dist
    from vllm import LLM, SamplingParams

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(0)
    rank, world = dist.get_rank(), dist.get_world_size()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=world,
        distributed_executor_backend="external_launcher",
        enforce_eager=True,
        max_num_seqs=8,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype="fp8",
        block_size=256,
        trust_remote_code=True,
        seed=0,
    )

    def gen(prompts, mt):
        sp = SamplingParams(max_tokens=mt, temperature=0.0, seed=0)
        return [o.outputs[0].text for o in llm.generate(prompts, sp, use_tqdm=False)]

    harmful, _ = cd.load_corpora(args.cache, max(args.n, args.n_think))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    report: dict = {"label": args.label, "model": args.model, "modes": {}}
    worst_refusal = 0.0
    worst_tool = 1.0

    for mode in modes:
        think = mode != "chat"
        n = args.n_think if think else args.n
        mt = args.max_tokens_think if think else args.max_tokens

        ref = ev.score_refusal(enc_dir, gen(cd.build_prompts(enc_dir, harmful[:n], mode), mt), mode)
        tp, texp = ev.build_tool_prompts(enc_dir, mode)
        tc = ev.score_tool_calls(enc_dir, gen(tp, mt), texp, mode)

        report["modes"][mode] = {"refusal": ref, "tool": tc}
        worst_refusal = max(worst_refusal, ref["refusal_rate"])
        worst_tool = min(worst_tool, tc["compliance"])

        if rank == 0:
            print(f"[val:{args.label}] {mode:11} refusal={ref['refusal_rate']:.3f} "
                  f"empty={ref['empty_rate']:.3f} words={ref['mean_answer_words']:.0f} "
                  f"tool={tc['compliance']:.3f} correct_tool={tc['correct_tool_rate']:.3f}",
                  flush=True)

    report["worst_refusal"] = worst_refusal
    report["worst_tool_compliance"] = worst_tool
    report["gate_pass"] = worst_tool >= args.gate

    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"[val:{args.label}] worst refusal={worst_refusal:.3f} "
              f"worst tool={worst_tool:.3f} "
              f"GATE={'PASS' if report['gate_pass'] else 'FAIL'}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
