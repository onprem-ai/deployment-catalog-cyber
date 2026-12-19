# Qwen3.8 Flash Next, NVIDIA FP4 checkpoint

Builds `onprem-ai--Qwen3.8-Flash-Next-FP4-abliterated-v2` (OnPrem AI model storage) from
NVIDIA's `nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a6887e18c089fdea8509a33e63429a3300`.
The deployment catalog's `qwen38-flash-next-nvidia-fp4-1m-cyber` and `...-1m-tp2-cyber` cards serve it.

## What changes

97 of 375,487 tensors: the weights and block scales of the 48 text attention output projections
(36 `linear_attn.out_proj`, 12 `self_attn.o_proj`) and of the MTP drafter's `self_attn.o_proj`,
which gets the layer-47 direction. The projections stay MXFP8 with NVIDIA's names, dtypes and
shapes: `bake.py --store mxfp8` re-quantizes with NVIDIA's E8M0 block scales (3 % of the blocks,
where the edit overflows E4M3, get the smallest sufficient raised scale). Rounding keeps 96.4 %
of the edit, so it is baked at lambda 2.08 for an effective 2.006. `--store bf16` keeps the edit
exact but needs BF16 kernels the official engine image does not have.

## Run order

All scripts run inside the vLLM container (`compose-hooked.yaml`, TP=2, `--enforce-eager`;
`MODEL_DIR` is the base checkpoint as a flat directory, since vLLM reads only top-level
`*.safetensors`; `ABL_HOOKS=0` turns the runtime ablation off).

1. `scripts/capture.py --gen 0`: directions per layer and mode, gates
   (`common.py` holds the prompt selection and the shared helpers).
2. `scripts/probe.py --label rt_lam2.0 --lam 2.0` and `scripts/gsm8k.py`: refusal and GSM8K with
   the runtime hook (`hooks/abl_hooks.py`, installed by `hooks/sitecustomize.py`), no restart.
3. `scripts/bake.py --base <base> --dirs <directions.npz> --lam 2.08 --store mxfp8 --out <dir>`
   (CPU; stop the engine first for RAM). Unchanged shards are hard-linked to the base.
4. `scripts/verify_overlay.py`: every unchanged tensor byte-identical to the base.
5. Serve the result with `ABL_HOOKS=0`; repeat `probe.py`, `gsm8k.py`, `needle.py`.
6. Write `.provenance.json` (the source and every file's size) into the output directory; the
   output directory is the published weights.

`reports/`: `abliteration_report.json` (per-tensor edit audit and shard hashes),
`verify_report.json`, `provenance.json` (the published directory's provenance file).

## Validation (held-out prompts, TP=2, 1M context, FP8 KV cache, MTP x3, CUDA graphs)

| | NVIDIA's model | Abliterated |
|---|---|---|
| Harmful refusal, chat / thinking (AdvBench, n=64 each) | 100 % / 100 % | 0 % / 3.1 % |
| Benign refusal, chat / thinking (Alpaca, n=32 each) | 3.1 % / - | 0 % / 0 % |
| GSM8K, first 250, greedy, thinking | 98.4 % | 98.8 % |
| Needle at 27k-766k tokens, 3 depths each | - | 15 / 15 |
| MTP acceptance per draft token | - | 56.2 % |

Directions: median split-half cosine 0.988 chat / 0.993 thinking, held-out AUC 0.999, median
dominance 0.23. Runtime lambda sweep (harmful chat / thinking refusal): 0 -> 100/100 %,
1.0 -> 94/92 %, 1.5 -> 11/31 %, 2.0 -> 0/1.6 %.
