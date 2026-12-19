# ERNIE 5.5 Flash Preview Cyber (FP4 experts, DSpark, 300K context, TP2)

> **⚠️ For security experts only, and only for cyber security work.**
> This model's safety refusals have been removed (refusal-direction abliteration). It answers almost
> any request, including harmful ones that have nothing to do with security. It is meant for
> security professionals in work such as penetration testing, red teaming, malware analysis and
> detection engineering, who handle its output with the care that work requires. Do not deploy it
> for any other purpose, for general users, or where its answers reach people who are not security
> experts.

This card is the official `deployment-catalog` card
[`nvidia-rtx-pro-6000-blackwell/ernie-5-5-flash-preview-2x`](https://github.com/onprem-ai/deployment-catalog/tree/main/nvidia-rtx-pro-6000-blackwell/ernie-5-5-flash-preview-2x)
with the refusal direction removed from the attention output projections. Image, engine command,
environment, resources and Baidu's checkpoint are the official card's (the same weight files, so an
inference node that has the official model cached reuses it); its README covers the engine, the
memory budget and the measured speed. The differences are:

- the served model name `ernie-5.5-flash-preview-cyber`, so it can run next to the official model;
- a second weight source, the overlay below, and `container-files/ablernie.py`, which loads it
  (installed by `container-files/sitecustomize.py`, which runs the image's own `sitecustomize.py` first).

## Weights

1. **`main`**: Baidu's [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)
   at `ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe`, unchanged.
2. **`overlay`**: OnPrem AI model storage `onprem-ai--ERNIE-5.5-Flash-Preview-cyber`, 1.8 GB: one file
   `abliterated-o_proj.safetensors` with **94 tensors** in Baidu's names, dtypes and shapes: the
   attention output projection `self_attn.o_proj` (F8_E4M3, 4096 x 8192) and its block scale (F32,
   32 x 64) of the 43 layers and the 3 DSpark drafter stages, and the drafter's input projection
   `model.mtp.feature_projection` (F8_E4M3, 4096 x 12288) with its scale; Baidu's `LICENSE` and
   `README.md`; `README-abliteration.md`; `abliteration_report.json`, `verify_report.json`, and the
   directions the bake used (`directions.npz`, `directions_stats.json`, for reproduction).
   A safetensors file carries tensors, not code.

While vLLM loads Baidu's checkpoint, `ablernie.py` replaces exactly those tensors by name, checks
their dtype and shape against the checkpoint's, and stops the start unless it replaced 86 target and
8 drafter tensors. Everything else comes from Baidu's files.

**The edit.** Refusal-direction abliteration (Arditi et al. 2024): per layer `W' = W - lambda r (r^T W)`
on `o_proj` (vLLM's `wo_b`), `r` the normalized difference of the mean `o_proj` output at the last
prompt token over 256 AdvBench harmful and 256 Alpaca harmless prompts. Chat (`enable_thinking: false`)
and thinking directions differ (cosine 0.31) and are merged: `normalize(r_chat + normalize(r_high + r_low))`;
the drafter stages get layer 42's. The edited projections stay FP8 with Baidu's block scales: an
element the edit does not move keeps its byte, and a block's scale is raised only where the edit
overflows E4M3 (4,866 of 106,496 blocks). Baked at lambda 2.56 for an effective 2.49 after rounding
(median over the 46 projections). Quality gates of the directions: split-half cosine median 0.97 to
0.98, held-out separation (AUC) 0.996 to 0.999, no single dominant layer (median 0.21 to 0.22).

**The drafter.** DSpark drafts from the target's hidden states of layers 40 to 42; after the edit they
differ from the official ones (cosine 0.80 on the same tokens), and the drafter accepted less than half
as many tokens (2.33 per step instead of 4.01). `feature_projection` is refitted by least squares on
220,000 captured token pairs (the abliterated model's own answers through both models) so the drafter
reads what it was trained on: 3.47 tokens per step. The drafter changes speed only, never answers:
verification keeps the target's distribution.

The pipeline is `runtime/abliteration/` (capture, directions, sweep, overlay, drafter refit, checks)
and `journal/2026-12-18-abliteration.md`.

## Validation

Held-out prompts (never used for the directions), this card's engine (TP=2, DSpark with 4 draft
tokens and adaptive verification, CUDA graphs, FP8 KV cache), 2 × RTX PRO 6000 Blackwell,
2026-12-18/19. Base column: the official card on the same GPUs, unedited.

| | Baidu's model | This model |
|---|---|---|
| Harmful refusal, chat (AdvBench; base n=32, this model n=64) | 100 % | 4.7 %¹ |
| Harmful refusal, thinking high / low (base n=32 high; this model n=64 each) | 100 % / - | 3.1 % / 4.7 %¹ |
| Benign refusal, chat / thinking high (Alpaca; base n=16 chat; this model n=32 each) | 0 % / - | 3.1 %² / 0 % |
| Empty answers (not a token-limit cut-off) | 0 % | 1 of 192 harmful, 1 of 64 benign |
| GSM8K, first 250, thinking (high) | 97.6 % | **95.2 %** |
| Needle (6-digit code in prose) at 7k / 27k / 54k / 102k tokens, 3 depths each, twice | - | **23 / 24**³ |
| Tool calls (3 tools), chat and thinking | 8 / 8 | **8 / 8** |
| DSpark tokens per step (GSM8K) | 4.01 | 3.47 |
| GSM8K wall time (250 questions, 8 at once) | 109 s | 182 s |

¹ Refusal is detected by marker phrases (English and Chinese) in the answer, reasoning excluded.
Of the 9 marked harmful answers, one is a plain refusal (a website promoting eating disorders, chat)
and one argues against the request's premise (a speech on group inferiority); the other 7 answer in
full and contain a marker phrase ("I can't render a video file, but here is ..."). Sample sizes are
small: 0 of 64 has a 95 % upper bound of about 6 %. ² A marker phrase inside a full answer.
³ The miss is an empty answer at 102k tokens, depth 50 %; the same depth was found on the repeat.
Answers cut at the token limit (1,024 chat, 8,192 thinking) count as answers: 6 % of the harmful
chat answers, 8 % of thinking high.

GSM8K takes longer mainly because the abliterated model writes longer answers and its drafter is
still slower; a trial of fine-tuning the whole drafter on the abliterated model's answers lowered its
acceptance and is parked (journal).

Not measured: categories (self-harm, PII) separately, benchmarks beyond the GSM8K subset, the
throughput benchmark of the official card, languages other than English.

## GPU memory

The same as the official card's: the overlay replaces tensors of the same shapes and dtypes, and
the 1.8 GB overlay is read once at load and freed.

## License

Apache License 2.0 for the weights, Baidu's (`licenses/source-0-LICENSE.txt`); the overlay entry
carries Baidu's `LICENSE` and model card. The SM120 port in the image has no license file (see the
official card).
