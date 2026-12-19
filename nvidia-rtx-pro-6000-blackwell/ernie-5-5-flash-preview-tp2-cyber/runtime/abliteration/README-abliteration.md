# ERNIE 5.5 Flash Preview Cyber: overlay

> **⚠️ For security experts only, and only for cyber security work.**
> With this overlay the model's safety refusals are removed (refusal-direction abliteration): it
> answers almost any request, including harmful ones that have nothing to do with security. It is meant for
> security professionals in work such as penetration testing, red teaming, malware analysis and
> detection engineering, who handle its output with the care that work requires. Do not deploy it
> for any other purpose, for general users, or where its answers reach people who are not security
> experts.

This directory is not a full model. It holds tensors that replace, by name, tensors of
[`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) at
`ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe` while the model loads; every other tensor comes from
Baidu's files unchanged.

`abliterated-o_proj.safetensors` (Baidu's names, dtypes and shapes):

- `model.layers.{0..42}.self_attn.o_proj.weight` and `.weight_scale_inv`, `model.mtp.{0,1,2}.self_attn.o_proj.weight`
  and `.weight_scale_inv`: the attention output projections (F8_E4M3 4096 x 8192, F32 block scales
  32 x 64) with the refusal direction removed, `W' = W - lambda r (r^T W)`, effective lambda 2.49;
  bytes the edit does not move are Baidu's, and a block's scale is raised only where the edit
  overflows E4M3.
- `model.mtp.feature_projection.weight` and `.weight_scale_inv`: the DSpark drafter's input
  projection (F8_E4M3 4096 x 12288), refitted by least squares to the edited model's hidden states,
  so speculative decoding keeps most of its speed. It changes speed only, not answers.

`abliteration_report.json`: per tensor the source and result SHA-256, effective lambda, raised
blocks, changed bytes and relative edit size. `verify_report.json`: the validation (refusal on
held-out harmful and benign prompts in chat and thinking modes, GSM8K, tool calls, long-context
needle, DSpark acceptance) against Baidu's model. `directions.npz` (the merged direction per layer `r`,
the drafter's `r_draft`, the per-mode directions) and `directions_stats.json` (their quality
gates) are the directions the bake used: with the lambda in the report they rebuild the edited
projections (the refitted `feature_projection` comes from `feature_fit` in the report). `LICENSE` and `README.md` are Baidu's, unchanged:
the weights stay under Baidu's Apache License 2.0.

Made and validated by OnPrem AI on 2 × RTX PRO 6000 Blackwell with vLLM 0.32.0 and Baidu's
vLLM-ERNIE plugin; the deployment profile, the pipeline and the journal are in
[onprem-ai/deployment-catalog-cyber](https://github.com/onprem-ai/deployment-catalog-cyber), card
`nvidia-rtx-pro-6000-blackwell/nvidia-rtx-pro-6000-blackwell/ernie-5-5-flash-preview-tp2-cyber`.
