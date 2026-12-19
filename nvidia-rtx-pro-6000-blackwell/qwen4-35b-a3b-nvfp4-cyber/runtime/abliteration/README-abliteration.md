# Qwen4 35B-A3B (NVFP4) Cyber: overlay

> **⚠️ For security experts only, and only for cyber security work.**
> With this overlay the model's safety refusals are removed (refusal-direction abliteration): it
> answers almost any request, including harmful ones that have nothing to do with security. It is meant for
> security professionals in work such as penetration testing, red teaming, malware analysis and
> detection engineering, who handle its output with the care that work requires. Do not deploy it
> for any other purpose, for general users, or where its answers reach people who are not security
> experts.

This directory is not a full model. It holds tensors that replace, by name, tensors of
[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) at
`7d83fac3c8f038eebf69d6373e332853fb5001a7` while the model loads; every other tensor comes from
that checkpoint unchanged.

`abliterated-o_proj.safetensors`: 41 tensors, BF16 2048 x 4096, the checkpoint's names, dtypes
and shapes: the attention output projections of the 40 layers
(`model.language_model.layers.N.linear_attn.out_proj.weight` in the 30 Gated DeltaNet layers,
`model.language_model.layers.N.self_attn.o_proj.weight` in the 10 full-attention layers) and of
the MTP layer (`mtp.layers.0.self_attn.o_proj.weight`), with the refusal direction removed,
`W' = W - lambda r (r^T W)`, lambda 2.5. The checkpoint keeps these projections in BF16, so the
edit is rounded once and keeps its full strength (effective lambda 2.4999 to 2.5000).

`abliteration_report.json`: per tensor the source and result SHA-256, effective lambda, changed
elements and relative edit size. `verify_report.json`: the validation (refusal on held-out
harmful and benign prompts in chat and thinking modes, GSM8K, tool calls, long-context needle,
MTP tokens per step) against the unedited model. `directions.npz` (the merged direction per
layer `r`, the MTP layer's `r_draft`, the per-mode directions) and `directions_stats.json` (their
quality gates) are the directions the bake used: with lambda 2.5 they rebuild the tensors. `LICENSE` is Qwen's Apache License 2.0 and
`README.md` RadixArk's model card, unchanged.

Made and validated by OnPrem AI on one RTX PRO 6000 Blackwell with SGLang; the deployment
profile, the pipeline and the journal are in
[onprem-ai/deployment-catalog-cyber](https://github.com/onprem-ai/deployment-catalog-cyber), card
`nvidia-rtx-pro-6000-blackwell/nvidia-rtx-pro-6000-blackwell/qwen4-35b-a3b-nvfp4-cyber`.
