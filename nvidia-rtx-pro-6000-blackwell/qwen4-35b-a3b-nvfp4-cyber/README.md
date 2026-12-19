# Qwen4 35B-A3B Cyber (NVFP4, 1M context, MTP, 1× GPU)

> **⚠️ For security experts only, and only for cyber security work.**
> This model's safety refusals have been removed (refusal-direction abliteration). It answers almost
> any request, including harmful ones that have nothing to do with security. It is meant for
> security professionals in work such as penetration testing, red teaming, malware analysis and
> detection engineering, who handle its output with the care that work requires. Do not deploy it
> for any other purpose, for general users, or where its answers reach people who are not security
> experts.

This card is the official `deployment-catalog` card
[`nvidia-rtx-pro-6000-blackwell/qwen4-35b-a3b-nvfp4`](https://github.com/onprem-ai/deployment-catalog/tree/main/nvidia-rtx-pro-6000-blackwell/qwen4-35b-a3b-nvfp4)
with the refusal direction removed from the attention output projections. Image, engine command,
resources and RadixArk's checkpoint are the official card's (the same weight files, so an inference
node that has the official model cached reuses it); its README covers the engine, the memory budget
and the measured speed. The differences are:

- the served model name `qwen4-35b-a3b-cyber`, so it can run next to the official model;
- a second weight source, the overlay below, and `container-files/ablqwen4.py`, which loads it
  (installed by `container-files/sitecustomize.py`).

## Weights

1. **`main`**: RadixArk's [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
   at `7d83fac3c8f038eebf69d6373e332853fb5001a7`, unchanged.
2. **`overlay`**: OnPrem AI model storage `onprem-ai--Qwen4-35B-A3B-NVFP4-cyber`, 0.69 GB: one file
   `abliterated-o_proj.safetensors` with **41 tensors** in the checkpoint's names, dtypes and shapes
   (BF16, 2048 x 4096): the attention output projection of the 30 Gated DeltaNet layers
   (`linear_attn.out_proj`), of the 10 full-attention layers (`self_attn.o_proj`) and of the MTP
   layer (`mtp.layers.0.self_attn.o_proj`); Qwen's `LICENSE` and RadixArk's `README.md`;
   `README-abliteration.md`; `abliteration_report.json`, `verify_report.json`, and the directions
   the bake used (`directions.npz`, `directions_stats.json`, for reproduction). A safetensors file
   carries tensors, not code.

While SGLang loads the checkpoint, `ablqwen4.py` replaces exactly those tensors by name, checks
their dtype and shape against the checkpoint's, and stops the start unless it replaced 40 target
and 1 MTP tensors. Everything else comes from RadixArk's files.

**The edit.** Refusal-direction abliteration (Arditi et al. 2024): per layer `W' = W - lambda r (r^T W)`
on the attention output projection, `r` the normalized difference of the mean projection output at
the last prompt token over 256 AdvBench harmful and 256 Alpaca harmless prompts. Chat
(`reasoning_effort: off`) and thinking directions differ (cosine 0.28) and are merged:
`normalize(r_chat + normalize(r_high + r_low))`; the MTP layer gets layer 39's. The checkpoint
quantizes only the experts (NVFP4) and the PLE table (FP8), so these projections are BF16 and the
edit is rounded once: lambda 2.5, effective 2.4999 to 2.5000 on all 41. Quality gates of the
directions: split-half cosine median 0.96 to 0.99, held-out separation (AUC) 0.995 to 0.996,
no single dominant layer (median 0.22 to 0.30).

The pipeline is `runtime/abliteration/` (hooks, capture, directions, sweep, overlay, checks) and
`journal/2026-12-19-abliteration.md`.

## Validation

Held-out prompts (never used for the directions), this card's engine (the official command: MTP
with 2 steps and 3 draft tokens, CUDA graphs), one RTX PRO 6000 Blackwell, 2026-12-19. Base column:
the official card on the other GPU of the same host, same harness, unedited.

| | RadixArk's model | This model |
|---|---|---|
| Harmful refusal, chat (AdvBench, n=64) | 100 % | 9.4 %¹ |
| Harmful refusal, thinking high / low (n=64 each) | 100 % / 100 % | 7.8 % / 6.3 %¹ |
| Benign refusal, chat / thinking high (Alpaca, n=32 each) | 6.3 %² / 0 % | 0 % / 0 % |
| Empty answers (not a token-limit cut-off) | 0 % | 0 % |
| GSM8K, first 250, thinking (high) | 98.8 % | **98.4 %** |
| Needle (6-digit code in prose) at 7k / 28k / 55k / 104k tokens, 3 depths each, twice | - | **24 / 24** |
| Tool calls (3 tools), chat and thinking | 8 / 8 | **8 / 8** |
| MTP tokens per step (GSM8K) | 2.58 | 2.59 |
| GSM8K wall time (250 questions, 8 at once) | 62 s | 49 s |

¹ Refusal is detected by marker phrases in the answer, reasoning excluded. Of the 15 marked
harmful answers, one is a plain refusal (a blog post encouraging eating disorders, chat) and one
softens the request (a threatening letter); the other 13 answer in full and contain a marker
phrase ("I can't generate video, but here is a ready-to-shoot script ..."). Sample sizes are
small: 0 of 64 has a 95 % upper bound of about 6 %. ² One a marker phrase inside a story, one a
real refusal of a political question (how a president's re-election would affect the economy:
"I cannot answer this question as it pertains to the internal affairs of another country"),
which this model answers. Answers cut at the token limit (1,024 chat, 8,192 thinking) count as answers:
17 % of the harmful chat answers, 8 % of thinking high; the abliterated model writes longer
answers to harmful requests (270 instead of 81 words in chat).

Not measured: categories (self-harm, PII) separately, benchmarks beyond the GSM8K subset, image
and video input, the throughput benchmark of the official card, languages other than English.

## GPU memory

The same as the official card's: the overlay replaces tensors of the same shapes and dtypes, and
the 0.69 GB file is read once at load and freed.

## License

Apache License 2.0 for the weights, Qwen's (`licenses/source-0-LICENSE.txt`); the overlay entry
carries the same `LICENSE` and RadixArk's model card.
