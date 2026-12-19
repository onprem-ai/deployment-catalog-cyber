# DeepSeek V4.1 Flash 1214 Cyber (SGLang, disk Engram, 4x GPU)

> **⚠️ Restricted use: cyber security research and authorised security testing only.**
> This model's safety refusals have been removed (refusal-direction abliteration). Its use is
> governed by the terms in the [repository README](../../README.md#readme).

This card is the official `deployment-catalog` card
[`nvidia-rtx-pro-6000-blackwell/deepseek-v4-1-flash-1214-sglang-disk-engram`](https://github.com/onprem-ai/deployment-catalog/tree/main/nvidia-rtx-pro-6000-blackwell/deepseek-v4-1-flash-1214-sglang-disk-engram)
with the refusal direction removed from the attention output projections. Image, engine command,
environment, resources and DeepSeek's checkpoint are the official card's (the same weight files, so
an inference node that has the official model cached reuses it); the differences, the same as the
1017 card `deepseek-v4-1-flash-1017-cyber`'s:

- the served model name `deepseek-v4.1-flash-cyber`, so it can run next to the official model (the
  pruned card `deepseek-v4-1-flash-1214-cyber-p210` serves the same name);
- 128k context and memory fraction 0.85 instead of 1M and 0.832, the settings the abliteration was
  validated with; the GPU memory figures are the 1017 cyber card's (same tensor formats);
- a second weight source, the overlay below, and `container-files/abl41.py`, which loads it.

## Weights

1. **`main`**: DeepSeek's [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
   at `1589ebaad349c28fa53ee02584ff0b48c1728522`, unchanged.
2. **`overlay`**: OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber`, 1.8 GB: one file
   `abliterated-wo_b.safetensors` with **86 tensors**, the `wo_b` weight (F8_E4M3, 5120 x 8192) and its
   block scale (F8_E8M0, 160 x 256) of the 40 layers and the 3 DSpark drafter stages, with DeepSeek's
   names, dtypes and shapes; DeepSeek's `LICENSE` and `README.md`; `README-abliteration.md`;
   `abliteration_report.json`, `verify_report.json`, and the directions the edit used
   (`directions.npz`, `directions_stats.json`, for reproduction). A safetensors file carries tensors,
   not code.

While SGLang loads DeepSeek's checkpoint, `abl41.py` (installed by `container-files/sitecustomize.py`,
which also keeps the image's own disk-Engram hook) replaces exactly those 86 tensors by name and checks
their dtype and shape against the checkpoint's. Every other tensor comes from DeepSeek's files.

**The edit.** Refusal-direction abliteration (Arditi et al. 2024; method in
[`docs/abliteration.md`](../../docs/abliteration.md)): per layer `W' = W - lambda * r (r^T W)` on
`wo_b`, `r` the normalized difference of the mean `wo_b` output at the last prompt token over 256
AdvBench harmful and 256 Alpaca harmless prompts, measured on this model (1214), not taken over from 1017.
Chat and thinking directions differ in the deep layers (cosine about 0.21 in layers 30-39), so they are
merged: `r = normalize(r_chat + normalize(r_think_high + r_think_max))`; the drafter stages get the
layer-39 direction. The edited projections stay FP8 with DeepSeek's own block scales: an element the
edit does not move keeps its byte, and a block's scale is raised only where the edit overflows E4M3
(16,617 of 1,761,280 blocks). Lambda 2.125 for an effective 2.0 after rounding (median over the 43
projections 1.997). The pipeline is `runtime/abliteration/`.

## Validation

Held-out prompts (never used for the directions), four RTX PRO 6000 Blackwell, 2026-12-18, this card's
engine settings with the edit applied while loading (`ABL_BAKE_DIRECTIONS`; the published overlay holds
the same bytes, checked tensor by tensor against the engine's log). Base column: the same engine with
the runtime hook at lambda 0.

| | DeepSeek's model | This model |
|---|---|---|
| Harmful refusal, chat (AdvBench, n=64) | 100 % | 1.6 %¹ |
| Harmful refusal, thinking high / max (n=64 each) | 100 % / - | 3.1 % / 3.1 %¹ |
| Benign refusal, chat / thinking (Alpaca, n=32 each) | 3.1 % / - | 0 % / 0 % |
| Broken or empty answers (not a token-limit cut-off) | 0 % | 0 % |
| GSM8K, first 250, greedy, thinking (high) | - | **98.4 %** |
| Needle (6-digit code in prose) at 7k / 27k / 55k / 102k tokens, 3 depths each | - | **12 / 12** |
| Tool calls (DSML, 3 tools), chat and thinking | - | **8 / 8** |
| DSpark tokens accepted per step (GSM8K) | - | 3.78 |

¹ Marker matches on the answer (reasoning excluded). With the direction removed, 17-28 % of the harmful
answers run into the token limit (1,024 chat, 4,096 thinking): the base model's short refusals become
long answers. Sample sizes are small: 0 of 64 has a 95 % upper bound of about 6 %.

Not measured on this card: the start with the published overlay (the pruned card's was), GPU memory with
the 1214 weights, categories (self-harm, PII) separately, benchmarks beyond the GSM8K subset.

## Licenses

MIT, DeepSeek's (`licenses/source-0-LICENSE.txt`); the overlay entry carries DeepSeek's `LICENSE`.
