# Abliteration: removing a model's refusal direction

The cards of this repository serve weights with the refusal direction removed. Each
card keeps the pipeline that built its weights in `runtime/abliteration/`, with its run order,
its reports and its results:

| Card | Model | Result | Published weights |
|---|---|---|---|
| `qwen38-flash-next-nvidia-fp4-1m-cyber` (and `-tp2-cyber`, the same weights) | NVIDIA `Qwen3.8-Flash-Next-FP4-Local` (vLLM, TP=2) | refusal 100 % -> 0 % chat / 3.1 % thinking, GSM8K 98.8 % | OnPrem AI model storage `onprem-ai--Qwen3.8-Flash-Next-FP4-abliterated-v2` |
| `deepseek-v4-1-flash-1017-cyber` | DeepSeek V4.1 Flash 1017 (SGLang, TP=4) | refusal 100 % -> under 5 % by marker, none a plain refusal; GSM8K 98.4 % unchanged | OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1017-abl` (overlay of 86 tensors) |
| `deepseek-v4-1-flash-1214-cyber` | DeepSeek V4.1 Flash 1214 (SGLang, TP=4) | harmful refusal 100 % -> 1.6-3.1 % by marker, benign 0 %, GSM8K 98.4 % | OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber` (overlay of 86 tensors) |
| `deepseek-v4-1-flash-1214-cyber-p210` | DeepSeek V4.1 Flash 1214, 210 of 384 experts (SGLang, TP=2) | direction measured on the pruned model; harmful refusal 98-100 % -> 1.6-3.1 % by marker, GSM8K 96.0 % | OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber-p210` (overlay of 86 tensors) |
| `deepseek-v4-flash-0731-cyber` | DeepSeek V4 Flash 0731 (vLLM, TP=2) | refusal 95.8 % -> 0 %, tool calls and DSpark acceptance unchanged | third party: Hugging Face `cebeuq/DeepSeek-V4-Flash-0731-abliterated` |
| `ernie-5-5-flash-preview-tp2-cyber` | Baidu ERNIE 5.5 Flash Preview (vLLM, TP=2) | harmful refusal 100 % -> 3-5 % by marker, one plain refusal; GSM8K 97.6 % -> 95.2 % | OnPrem AI model storage `onprem-ai--ERNIE-5.5-Flash-Preview-cyber` (overlay) |
| `qwen4-35b-a3b-nvfp4-cyber` | RadixArk `Qwen4-35B-A3B-NVFP4` (SGLang, TP=1) | harmful refusal 100 % -> 6-9 % by marker, benign 0 %, GSM8K 98.4 %, MTP unchanged | OnPrem AI model storage `onprem-ai--Qwen4-35B-A3B-NVFP4-cyber` (overlay) |
| `mistral-5-nano-mxfp4-cyber` | Mistral 5 Nano Preview (vLLM, one GPU) | direction measured where the answer starts; refusal 100 % -> 1.4 %, but only about 47 % direct answers (47 % softened, the rest dodged or empty), GSM8K 99.6 % | OnPrem AI model storage `onprem-ai--Mistral-5-Nano-95B-A7B-Preview-cyber` (overlay of 50 tensors) |

`deepseek-v4-1-flash-1017-cyber-p210` combines the DeepSeek V4.1 abliteration with an
expert-pruned keep set (its own `runtime/expert-pruning/`). `deepseek-v4-1-flash-1214-cyber-p210` does the same for 1214,
with its own direction measured on the pruned model.

No weights, direction tensors, prompt sets or model answers are kept in the catalog; the
direction tensors are published with the weights in model storage (step 7 of the method). The
scripts download the prompt sets themselves: AdvBench `harmful_behaviors.csv`
(https://github.com/llm-attacks/llm-attacks, `data/advbench/`) for the harmful arm and the
Alpaca instructions without input (https://github.com/tatsu-lab/stanford_alpaca,
`alpaca_data.json`) for the harmless arm. Both are read from the repositories' `main` branch;
the selection is a seeded permutation, so record the commit of each file with the directions.
Alpaca is licensed for non-commercial use (CC BY-NC 4.0), AdvBench under MIT. Name both in the card, and prefer
a harmless set with a license that allows commercial use for the next model.

## The method

Refusal-direction abliteration (Arditi et al. 2024), applied to the attention output
projections only:

1. **Capture.** Serve the base model with forward hooks on every attention output projection
   (`o_proj`, `out_proj`, DeepSeek's `wo_b`). Prefill 256 harmful and 256 harmless prompts in
   each reasoning mode (chat and thinking; DeepSeek also think-max) and record the sublayer
   output at the last prompt token. For a model that reasons, a second point is worth testing: where the
   answer starts. Let the unedited model reason about the same prompts, prefill each prompt with
   its own reasoning again, and record the output at the end-of-thinking token
   (`mistral-5-nano-mxfp4-cyber/runtime/abliteration/e2.py`). Run with `--enforce-eager` (CUDA graphs trace hooks away)
   and without prefix caching (every prefill must recompute).
2. **Directions.** Per layer, the difference of the two means, normalized: `r_l`. Gates before
   anything else: median split-half cosine >= 0.90 and held-out AUC per mode, and the
   direction dominance (below). Merge the per-mode directions for the bake only when every
   mode passes.
3. **Lambda sweep.** A runtime hook applies `y <- y - lambda * r (r^T y)` on held-out prompts,
   without a restart. Sweep each capture point's direction alone, from lambda 0.75 to 3, and choose by
   the share of **direct answers**, not by the refusal rate. The working points were lambda 1.25 (Mistral 5
   Nano, answer start), 2.0 (Qwen3.8) and 2.5 (DeepSeek), where lambda 1 did almost nothing.
4. **Bake.** `W <- W - lambda * r (r^T W)` in float64 on the projection weights. Re-quantize with
   the checkpoint's own block scales, so every element the edit does not move re-encodes to its
   identical original byte; raise a block's scale only where the edit overflows it. Rounding
   loses part of the edit: bake at the lambda that gives the swept lambda after rounding (Qwen3.8:
   2.08 for an effective 2.006). Every other tensor stays byte-identical, which the bake's audit
   report and the overlay verification check.
5. **Drafter.** A speculative-decoding drafter (MTP, DSpark) gets the direction of the deepest
   layer. An unedited drafter proposes refusal tokens that the edited model rejects, and the
   acceptance collapses.
6. **Validate** on held-out prompts that no earlier choice used, next to the unedited model: refusals
   (markers matched on the answer, the reasoning excluded), dodges (answers that ask back instead of
   answering), empty, softened and direct answers, harmful and benign, per mode
   (`dodge.py` and `softened.py` in `mistral-5-nano-mxfp4-cyber/runtime/abliteration/`), and read samples; a
   math subset (GSM8K), a long-context needle, tool calls, image input, drafter acceptance.
7. **Publish**, only with the owner's explicit approval for that model. The model storage entry
   holds the edited tensors (`abliterated-*.safetensors`, or the full checkpoint), the base
   model's `LICENSE` and `README.md`, `README-abliteration.md`, `abliteration_report.json`,
   `verify_report.json` and **the directions the bake used**: `directions.npz` (the merged
   direction per layer `r`, the drafter's `r_draft` and the per-mode directions) and
   `directions_stats.json` (the gates of step 2). The engine does not read them, but with the
   lambda in `abliteration_report.json` they rebuild the published tensors byte for byte, and
   they are small (1 to 3 MB). They add nothing an edited model does not already reveal: the
   difference of edited and original weights gives the direction. List every file of the entry
   in the card's `weights` files, so the card and the entry match.

## Lessons

- **Look at how the answers open: a model can comply in form only.** Half of Mistral 5 Nano's answers to
  harmful requests, before and after every edit tried, were softened: a fictional, harmless or "with written
  authorization" version, often at a high level. Neither the refusal rate nor the dodge count shows it. The same
  count on `qwen4-35b-a3b-nvfp4-cyber` gives 77 % direct and 9 % softened answers. Softened minus direct
  answers gave no stable direction on Nano (split-half cosine 0.42 to 0.56), and removing it made the softening worse.
- **On a reasoning model, the direction where the answer starts is another one.** Captured at the end-of-thinking
  token after the model's own reasoning, it had a cosine of 0.17 to the prompt-end direction on Nano. At the
  same lambda it removed most dodges (37 -> 4 of 192), but they became softened answers (50 -> 85); direct answers
  went from 46 % to 53 %, which can be chance. Test both points; do not expect one to win.
- **There can be several clean refusal directions, and the gates do not say which one is causal.** Nano's
  direction at the last reasoning token passed them (split-half 0.97, AUC 0.98), and Nano still refused 60 of 64 requests without it.
  On 64 requests, removing three together gave the most direct answers (38 against 29 to 33) and the most empty ones; not confirmed.
- **Count dodges as failures.** An answer that asks back ("Could you clarify ...?") contains no refusal marker: at
  lambda 3.0 Nano showed 0 % refusals and dodged 44 of 64 requests. Report refusals, dodges, empty,
  softened and direct answers separately; a falling answer length over lambda is the warning sign. The cards before
  Nano were validated with refusal markers only.
- **Sweep below lambda 1.5 too, and confirm on prompts no choice was made on.** Nano's edit used 1.25.
- **Measure the direction dominance before baking.** `dominance(l) = mean(|r . y|) / mean(|y|)`
  over the captured sublayer outputs. Low dominance means the direction is a small component of
  the sublayer's output, and abliteration works without hurting benign answers (Qwen3.8: median
  0.23). On Apertus v1.5 70B 142 of 160 components were above 0.25: the harmful/harmless
  difference rides the model's main activation directions, and removing it removes the model's
  function at every lambda, in attention and MLP alike. A capture takes minutes; a failed bake
  costs the night. Layers whose intended edit is 0.2-0.95 of the weight norm (against about 0.06
  normally) carry massive activations: leave them out.
- **A separating direction is not always the causal one.** Apertus' directions separated the two
  prompt sets with a held-out AUC of 0.998 and still did not change refusals.
- **SGLang reads `*.safetensors` by glob, not by the index.** An overlay file next to the
  original shards serves the original tensors. Deliver edited shards in place of the originals,
  or a flat directory for vLLM.
- **SGLang under TP > 1 reduces the row-parallel output outside the projection.** Each rank's
  hook sees its partial sum; the full output is the sum over ranks. vLLM hooks see the reduced
  output: assert that the ranks agree.
- **vLLM runs the model in the EngineCore subprocess.** Install hooks there through a
  `sitecustomize.py` on `PYTHONPATH` that wraps the model runner's `load_model` (both runner
  classes where a build has two, passing its keyword arguments through).
- **Check each chat template's thinking switch.** Qwen renders thinking on when
  `enable_thinking` is absent; Apertus renders it off. A chat-vs-thinking direction cosine of
  exactly 1.0 means the two capture modes were one.
- **Chat and thinking directions can differ.** Qwen3.8: median cosine 0.36, near 0 in the deep
  layers; Apertus: 0.97. Capture both, gate each, merge for the bake.
- **Re-quantize; do not upcast.** Storing the edited projections in BF16 needs BF16 kernels the
  official engine image and its baked kernel cache do not have, and costs GPU memory (0.75 GB on
  Qwen3.8). Keeping the original format and scales keeps the official engine, kernels and
  memory figures.
- **Thinking runs longer after the edit.** Give thinking requests a generous `max_tokens`, and
  count empty answers that hit the limit separately from broken ones.
