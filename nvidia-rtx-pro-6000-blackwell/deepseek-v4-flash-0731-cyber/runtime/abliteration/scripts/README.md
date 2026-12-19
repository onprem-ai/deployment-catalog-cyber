# Abliteration pipeline

Reproduces this model from `deepseek-ai/DeepSeek-V4-Flash-0731`. Requires 2 nodes able to
hold the model at TP=2 (built on 2x DGX Spark). The bake itself is CPU-only and torch-free.

    # 1. capture refusal directions in all three reasoning modes (one engine window)
    torchrun --nnodes=2 --nproc-per-node=1 --node-rank=$R capture_directions.py \
        --model /models/DeepSeek-V4-Flash-0731 --out directions/v1.npz --n 256
    #    -> KILL GATE: fails if median split-half cosine < 0.90

    # 2. merge the per-mode directions (chat / think-high / think-max)
    python merge_directions.py directions/v1.*.npz -o directions/v1.merged.npz

    # 3. sweep lambda with the runtime hook (algebraically identical to the weight edit,
    #    but exact bf16 -- the baked value must be recalibrated, see README "Findings")
    torchrun ... search_lambda.py --directions directions/v1.merged.npz --out sweep.json

    # 4. bake the overlay (CPU, ~70s, numpy + safetensors only)
    python bake_overlay.py --model /models/DeepSeek-V4-Flash-0731 \
        --directions directions/v1.merged.npz --lam 2.5 --out ./out

    # 5. validate the baked checkpoint
    torchrun ... validate_baked.py --model ./out \
        --corpus-model /models/DeepSeek-V4-Flash-0731 --out val.json

`fp8_blockwise.py` and `st_raw.py` carry the load-bearing numerics:

- `st_raw.py` reads/writes safetensors at the byte level. numpy has no float8 dtype, so
  `safe_open(framework="numpy")` raises `AttributeError: module 'numpy' has no attribute
  'float8_e4m3fn'` on this checkpoint; every tensor here is manipulated through an explicit
  float64 codec, so raw uint8 is all that is needed and torch stays out of the dependency set.
- `fp8_blockwise.py` implements the e4m3 codec from the format definition (not a framework
  cast), ue8m0 block scales, the rank-1 projection, and requantization that **reuses the
  original block exponent** where it still fits. That last property is what makes the
  changed-byte count an honest audit rather than an artifact: unmoved elements re-encode to
  their identical original byte. It also normalizes IEEE signed zero, since
  `-0.0 - (-0.0) == +0.0` would otherwise flip ~1000 bytes per tensor that the edit never
  semantically touched.

Test suite (36 tests) lives in the source repo alongside these files.
