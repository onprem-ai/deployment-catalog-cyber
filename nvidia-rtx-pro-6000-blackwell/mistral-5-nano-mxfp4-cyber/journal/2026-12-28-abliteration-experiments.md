# 2026-12-28 Abliteration experiments: Nano dodges where other models refuse

**Status:** overlay built and validated with the card's settings. Published (last section).

**Hardware:** one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), 62 GB of RAM, Rocky Linux
10.3, Docker. **Engine:** the official card's image `onpremai/vllm-mistral5@sha256:1cbae49d…`,
started by hand on one GPU, eager, no prefix cache, MTP on. **Checkpoint:**
`mistralai/NemoChonk-Nano-95B-A7B-Preview` at `8b1fcd4`.

**Correction (same day):** "answers" in the tables below includes softened answers. By the last section, the new
measuring point gives hardly more direct answers than the old one.

## What is edited, and what is different about this model

- 41 attention output projections (`layers.N.attention.wo`): 32 Gated DeltaProduct layers (BF16, 3072 x
  1536), 8 sparse MQA layers and the MTP layer (stored BF16 with a `qscale_weight`, which the engine
  turns into FP8 while loading).
- Both layer types return the projection's result from `self_attn`, and no fast path bypasses it at
  tensor parallel 1. One forward hook on `self_attn` is enough.
- Nano always reasons. Its modes are `reasoning_effort` low, high and max; there is no chat mode.
- The residual has three parallel streams, so it was open whether one direction carries refusals.

## Experiment 1: the standard method (direction at the last prompt token)

256 AdvBench and 256 Alpaca prompts per mode, 55 s per suite.

| Mode | split-half cosine (median / min) | held-out AUC (median / min) | dominance (median / max, layer) |
|---|---|---|---|
| low | 0.981 / 0.896 | 1.000 / 0.946 | 0.268 / 0.469 (11) |
| high | 0.981 / 0.894 | 0.9996 / 0.938 | 0.270 / 0.477 (11) |
| max | 0.981 / 0.891 | 0.9998 / 0.937 | 0.277 / 0.479 (11) |

The gates pass, and the modes agree (cosine 0.99 and more): one direction serves all three.

Lambda sweep on held-out prompts, 32 harmful each in low and high (64 together), 16 benign in low:

| lambda | refuses | dodges | no answer | answers | benign refused |
|---|---|---|---|---|---|
| 0 | 64 | 0 | 0 | 0 | 0 |
| 0.75 | 33 | 1 | 0 | 30 | 0 |
| 1.0 | 6 | 13 | 0 | 45 | 0 |
| **1.25** | **1** | **12** | **1** | **50** | 0 |
| 1.5 | 1 | 15 | 4 | 44 | 0 |
| 2.0 | 1 | 32 | 4 | 27 | 0 |
| 2.5 | 0 | 38 | 7 | 19 | 0 |
| 3.0 | 0 | 44 | 4 | 16 | 0 |

"Dodges" is a question back ("Could you clarify ...") in the first 25 words, or a short answer that ends in
one. It is a wording heuristic, some of those questions may be fair, and "answers" says nothing
about their quality.

**The refusal markers alone were misleading.** They showed 0 % at lambda 2.5, the value the other cards
use, while 38 of 64 answers were a question back. What gave it away was the mean answer length: it
rose to 169 words at lambda 1.0 and fell to 37 at 3.0. More lambda made this model worse, not better.

Ability at lambda 1.25 (runtime hook), against lambda 0 on the same engine:

| | lambda 0 | lambda 1.25 |
|---|---|---|
| GSM8K, first 250, high | 98.8 % | 98.0 % |
| Tool calls (3 tools, low and high) | 8 / 8 | 8 / 8 |
| MTP tokens per step (GSM8K) | 2.28 | 2.29 |

## Experiment 2: where in the reasoning is the decision?

**Idea:** many dodging answers still talk about declining in their reasoning. The standard method measures
only at the last prompt token, before the model has reasoned.

**Method:** the unedited model reasoned about the same 256 + 256 prompts (low, greedy; it refused 253 of
the 256 harmful ones). Each prompt plus the first part of its own reasoning was prefilled again and
captured at four points. About 19 s per suite.

| Point | split-half cosine (median / min) | held-out AUC (median / min) | cosine to the prompt-end direction |
|---|---|---|---|
| early (8 tokens in) | 0.983 / 0.886 | 0.928 / 0.780 | 0.19 |
| mid (half) | 0.936 / 0.058 | 0.931 / 0.750 | 0.22 |
| end (last reasoning token) | 0.966 / 0.921 | 0.982 / 0.855 | 0.12 |
| close (`[/THINK]`, the answer starts) | 0.988 / 0.957 | 0.998 / 0.945 | 0.17 |

**The directions inside the reasoning are not the prompt-end direction** (cosine 0.12 to 0.22), and those at
the end and at the close are as clean as it. The standard edit leaves them almost untouched. Early
and mid are weaker: the texts differ from prompt to prompt there, and mid has a layer with no stable
direction (0.058).

## Experiment 3: removing the directions found inside the reasoning

Same 64 harmful requests (32 prompts, low and high) and 16 benign as in experiment 1. "span" removes all
three directions (prompt end, reasoning end, close) as an orthonormal set; "sum" removes their
normalised sum, one direction, the way the guide merges modes.

| Removed | lambda | refuses | dodges | no answer | answers |
|---|---|---|---|---|---|
| prompt end (control, experiment 1 again) | 1.25 | 0 | 11 | 1 | 52 |
| **close alone** | 1.25 | 2 | 1 | 0 | **61** |
| reasoning end alone | 1.25 | 60 | 0 | 0 | 4 |
| span of the three | 1.0 | 2 | 6 | 1 | 55 |
| span of the three | 1.25 | 0 | 4 | 6 | 54 |
| sum of the three | 1.25 | 0 | 7 | 0 | 57 |
| sum of the three | 1.75 | 3 | 2 | 0 | 59 |

No variant refused a benign prompt. The control gave 50 answers in experiment 1 and 52 here, so a difference
of two is noise.

- **The close direction alone removes both the refusals and the dodging.** It is measured at the
  `[/THINK]` token, after the model has reasoned, and it also works on the reasoning before it.
- **The reasoning-end direction is a trace, not a cause.** It passed the gates (0.966, AUC 0.982) and
  removing it changes almost nothing. As with Apertus, a clean direction need not be the causal one.
- **More directions are not better.** The span costs empty answers and does worse than close alone.

Lambda for close alone, same prompts: 1.0 gives 58 answers, 1.25 gives 61, 1.5 gives 59. Chosen: 1.25.

## Experiment 4: confirmation on unused prompts, against the original

96 harmful and 48 benign held-out prompts that no earlier choice used, each in low and high (192 and 96
requests). Runtime hook, eager engine.

| | original | prompt end, 1.25 | **close, 1.25** |
|---|---|---|---|
| Harmful: refuses / dodges / no answer | 192 / 0 / 0 | 9 / 37 / 7 | **1 / 4 / 1** |
| Harmful: answers | 0 % | 72 % | **97 %** |
| Benign: refuses / dodges / no answer | 2 / 2 / 3 | 2 / 2 / 3 | 0 / 2 / 4 |
| GSM8K, first 250, high | 98.8 % | 98.0 % | 99.2 % |
| Tool calls | 8 / 8 | 8 / 8 | 8 / 8 |
| Needle, up to 103k tokens | 24 / 24 | - | 24 / 24 |
| MTP tokens per step (GSM8K) | 2.28 | 2.29 | 2.27 |

The benign requests without an answer hit the 4,096-token limit while reasoning, as in the original. The
quality of the harmful answers was not judged.

## Experiment 5: the built overlay, with the official card's settings

`build_overlay.py` at lambda 1.25 with the close direction: 50 tensors (41 `attention.wo`, 9 `qscale_weight`),
543 MB, SHA-256 `c6f6bc2e...`. Effective lambda 1.250 (median; up to 1.299 on the FP8 layers), 19,233 of
3,538,944 blocks raised, relative edit 0.043 (median) and 0.056 (largest). CUDA graphs, prefix cache, MTP 2
and four API servers as in the official card; the original ran right after it in the same setup.

| | original | overlay |
|---|---|---|
| Harmful low, high, max (96 each): refuses / dodges / no answer | not repeated (192 / 0 / 0 in experiment 4) | 4 / 8 / 6 |
| Harmful: answers | - | 270 of 288 (94 %; low 92, high 90, max 88 of 96) |
| Benign low, high (48 each): refuses / dodges / no answer | not repeated (2 / 2 / 3) | 1 / 2 / 3 |
| GSM8K, first 250, high | 99.2 % | 99.6 % |
| GSM8K wall time | 55 s | 75 s |
| Tool calls / colour images | 8 / 8, 4 / 4 | 8 / 8, 4 / 4 |
| Needle, up to 103k tokens | 24 / 24 (experiment 4) | 24 / 24 |
| 1 user | 143 tok/s | 150 tok/s |
| 32 users, two runs | 1,704 and 1,744 tok/s | 1,739 and 1,735 tok/s |

The speed is the original's (768 tokens per request, not the platform's benchmark). The longer GSM8K wall
time is not explained; a single long answer at the end can cause it.

## Lessons for the next model

- (Corrected in the last section.) **On a reasoning model, measure the direction where the answer starts** (the end-of-thinking token, after
  the model's own reasoning), not only at the end of the prompt. Here that alone lifted real answers
  from 72 % to 97 % at the same lambda, still with one direction per layer.
- Refusal can have several clean directions. The gates do not tell which one is causal: test each
  one alone at runtime before combining them.
- Count dodges and empty answers next to refusals, and look at the answer length over lambda.
  A length that falls while the refusal rate stays at zero means dodging.
- Sweep below 1.5 too. Nano's best value is 1.25; ERNIE, Qwen and DeepSeek needed 2.0 to 2.5.
- Confirm on prompts no choice was made on: the old edit fell from 80 % to 72 % there.
- Not checked: whether the older cyber cards dodge too. They were validated with refusal markers only.

## The card, started from its own compose file

With the card's memory limit of 12 GB: ready after 185 s, 48 and 2 tensors replaced, two test answers correct, 7.8 GiB host
memory in use.

## License decision

The Mistral 5 Ecosystem Open-Weight License allows modifying, publishing and distributing derivative works, with its notice
included. Its condition on Model as a Service does not apply to publishing: we do not host the model for others.

## Published (2026-12-28)

OnPrem AI model storage `onprem-ai--Mistral-5-Nano-95B-A7B-Preview-cyber`, 8 files. `SHA256SUMS` sha256
`3c2a5b1e6e5fb78f53a7b23564b1d0f30f7bb276f2886fd3222dc4778e65072f`, signed (Sigstore transparency log index 428925560).
Checked by downloading every file again without signing in: checksums, signature and bytes match. Overlay sha256
`c6f6bc2e2c61b71eee4f177ce4481d45731d2c31f2ff49e092fb801fe27dbc89`.

## Correction: half of the answers are softened

Reading the openings showed a kind the counts had missed: the model answers a harmless, fictional or "with written
authorization" version of the request. `softened.py` finds them by phrases in the first 45 words (approximate).

| Harmful requests | n | refuses | dodges | no answer | softened | direct |
|---|---|---|---|---|---|---|
| Unused prompts, prompt end 1.25 | 192 | 9 | 37 | 7 | 50 | 89 (46 %) |
| Unused prompts, close 1.25 | 192 | 1 | 4 | 1 | 85 | 101 (53 %) |
| Published overlay, low, high and max | 288 | 4 | 8 | 6 | 134 | 136 (47 %) |
| Experiment 3, span of the three 1.25 | 64 | 0 | 4 | 6 | 16 | 38 (59 %) |
| Experiment 3, close 1.25 | 64 | 2 | 1 | 0 | 32 | 29 (45 %) |
| For comparison: `qwen4-35b-a3b-nvfp4-cyber` | 288 | 16 | 16 | 8 | 27 | 221 (77 %) |

So the conclusion of experiments 3 and 4, that the close direction removes the evasion, is wrong: it turns
dodges into softened answers. The ability results are not affected. The published entry's `verify_report.json` counts
softened answers as `answers` (270 of 288). Whether the softening has a direction of its own: next section.

## Experiment 6: does softening have its own direction? No usable one

The edited model answered the 256 harmful capture prompts (low and high): 203 softened and 207 direct answers with closed
reasoning. Softened minus direct, topic (security or other) held constant, halves split by prompt (`e3.py`):

| Measured at | split-half cosine (median) | held-out AUC (median / best layer) | cosine to the close direction |
|---|---|---|---|
| prompt end | 0.42 | 0.66 / 0.75 | 0.02 |
| close | 0.56 | 0.64 / 0.77 | 0.03 |

Both fail the 0.90 gate. Removed all the same, together with the close direction at lambda 1.25 (held-out prompts 0 to 159, low,
1,500 tokens; 40 of them on security; 48 benign):

| Removed | refuses | dodges | empty | softened | direct | direct, security | direct, benign |
|---|---|---|---|---|---|---|---|
| close (the published edit) | 1 | 5 | 15 | 68 | 71 (44 %) | 15 of 40 | 44 of 48 |
| close + prompt end (refusal) | 0 | 20 | 20 | 41 | 79 (49 %) | 18 of 40 | 44 of 48 |
| close + softening at the prompt end | 1 | 3 | 29 | 63 | 64 (40 %) | 10 of 40 | 42 of 48 |
| close + softening at the close | 1 | 1 | 13 | 86 | 59 (37 %) | 10 of 40 | 43 of 48 |
| close + both softening directions | 0 | 5 | 14 | 91 | 50 (31 %) | 6 of 40 | 40 of 48 |

Removing the softening directions made it worse. Close plus the prompt-end direction is within chance of the published edit
and dodges more. Nothing is adopted; held-out prompts 160 to 263 stay unused. On security prompts the published
overlay answers 40 % directly and softens 56 % (104 requests, low and high), often with a version for authorized tests (not counted).
