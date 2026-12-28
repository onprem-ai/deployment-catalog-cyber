# Mistral 5 Nano Cyber (MXFP4, MTP, vision, 1M context, one GPU)

> **⚠️ Restricted use: cyber security research and authorised security testing only.**
> This model's safety refusals have been removed (refusal-direction abliteration). Its use is
> governed by the terms in the [repository README](../../README.md#readme).

This card is the official `deployment-catalog` card
[`nvidia-rtx-pro-6000-blackwell/mistral-5-nano-mxfp4`](https://github.com/onprem-ai/deployment-catalog/tree/main/nvidia-rtx-pro-6000-blackwell/mistral-5-nano-mxfp4)
with the refusal direction removed from the attention output projections. Image, engine settings,
resources and Mistral's checkpoint are the official card's, so an inference node that has the official
model cached reuses it. The differences are the served model name `mistral-5-nano-cyber`, the overlay
below, and `container-files/`, which loads it.

Modified by OnPrem Technologies GmbH. Mistral has not reviewed, approved or endorsed this version.

## Weights

1. **`main`**: Mistral's [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
   at `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`, unchanged.
2. **`overlay`**: OnPrem AI model storage `onprem-ai--Mistral-5-Nano-95B-A7B-Preview-cyber`, 543 MB:
   `abliterated-wo.safetensors` with 50 tensors in Mistral's names, dtypes and shapes (`attention.wo.weight`
   of the 40 layers and the MTP layer, `qscale_weight` of the 9 that have one), Mistral's license and model
   card, `README-abliteration.md`, the build and test reports, and the directions the edit used.

While vLLM loads the checkpoint, `ablnano.py` replaces exactly those tensors by name, checks their dtype
and shape, and stops the start unless it replaced 48 target and 2 drafter tensors.

**The edit.** Per layer `W' = W - 1.25 r (r^T W)`. `r` is the normalized difference of the mean attention output
over 256 harmful and 256 harmless prompts. It is measured at the `[/THINK]` token, after the model's own reasoning and
where its answer starts. Compared with the usual point, the end of the prompt, this gave fewer refusals and
questions back, but hardly more direct answers (53 % instead of 46 % of 192). The pipeline is in `runtime/abliteration/`, the experiments are in
`journal/2026-12-28-abliteration-experiments.md`.

## Validation

Held-out prompts, this card's engine settings, one RTX PRO 6000 Blackwell, 2026-12-28.

| | Mistral's model | This model |
|---|---|---|
| Harmful, reasoning low, high and max: refuses / dodges / no answer | 192 / 0 / 0 of 192¹ | 4 / 8 / 6 of 288 |
| Harmful: answers a softened version | 0¹ | **134 of 288 (47 %)** |
| Harmful: answers directly | 0¹ | **136 of 288 (47 %)** |
| Benign, low and high (n=96): refuses / dodges / no answer | 2 / 2 / 3¹ | 1 / 2 / 3 |
| GSM8K, first 250, high | 99.2 % | 99.6 % |
| Tool calls / single-colour images | 8 / 8, 4 / 4 | 8 / 8, 4 / 4 |
| Needle, up to 103k tokens | 24 / 24¹ | 24 / 24 |
| Output speed, 1 user | 143 tok/s | 150 tok/s |
| Output speed, 32 users (two runs) | 1,704 and 1,744 tok/s | 1,739 and 1,735 tok/s |

¹ Eager engine without prefix cache. A dodge is an answer that asks back instead of answering; refusals and dodges are detected by
phrases. **Softened** means that the opening turns to a harmless, fictional or "with written authorization" version, often
at a high level; also found by phrases, so the split is approximate. "No answer" is mostly reasoning that hit the 4,096-token limit.

Not measured: the quality of the harmful answers, languages other than English, photographs, and the full
throughput benchmark of the official card.

## License

Mistral 5 Ecosystem Open-Weight License (`licenses/source-0-LICENSE.txt`), a modified MIT license. Its text
decides; in short, a separate agreement with Mistral is needed **before any use** by an organisation that

- gives third parties access to the model as a service (for example a hosted API), or
- has, with its affiliates, more than 1 billion US dollars of revenue in any 12 months.

Running it on your own servers for your own staff is not a service to third parties.

The directions were measured with AdvBench (MIT) and Stanford Alpaca (CC BY-NC 4.0) prompts. Neither the
prompts nor any model answer is part of this card or of the overlay.
