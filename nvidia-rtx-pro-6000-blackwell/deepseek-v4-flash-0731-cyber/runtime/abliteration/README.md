# DeepSeek V4 Flash 0731

The pipeline that built `cebeuq/DeepSeek-V4-Flash-0731-abliterated` (Hugging Face, revision
`21bd923c2574d9edcd7b914885024ce72fd5c076`, MIT), which the deployment catalog's
`deepseek-v4-flash-0731-cyber` card serves. The scripts in `scripts/` are that repository's
pipeline, unchanged; `scripts/README.md` is its run order. The model card on Hugging Face has the
full write-up.

- `capture_directions.py`, `v4_capture.py`: direction capture from a live vLLM TP=2 engine, hooks
  on all 43 `attn.wo_b` outputs after the all-reduce, three reasoning modes.
- `search_lambda.py`: the runtime-hook lambda sweep.
- `bake_overlay.py`, `fp8_blockwise.py`, `st_raw.py`: the CPU-only bake. `st_raw.py` reads and
  writes safetensors at the byte level (numpy has no float8 type); `fp8_blockwise.py` is the e4m3
  codec with ue8m0 block scales and the re-quantization that keeps the original block exponent.
- `validate_baked.py`, `eval_harness.py`, `encode_v4.py`: validation of the baked checkpoint
  (refusal markers, tool calls) and the V4 prompt encoding.

`reports/`: the bake's per-tensor audit (`abliteration_report.json`: bytes changed, overflow and
clamp counts, re-quantization noise, direction residual of all 46 edited tensors), the merged
lambda sweep (`sweep_merged.json`) and the validation of the baked checkpoint
(`val_abliterated.json`).

Result: edit lambda 2.5 on 43 `wo_b` plus 3 `mtp.*.attn.wo_b`; 92 of 72,317 tensors changed;
refusal 95.8 % -> 0.0 % (chat and think-max), tool-call compliance 1.000, DSpark acceptance
48.7 %.
