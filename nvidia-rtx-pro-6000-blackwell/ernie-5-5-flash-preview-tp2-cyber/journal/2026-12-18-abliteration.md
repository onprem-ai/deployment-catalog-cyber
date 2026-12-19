# 2026-12-18 Abliteration: directions, lambda, overlay, validation, drafter speed

**Hardware:** 2 × NVIDIA RTX PRO 6000 Blackwell, 62 GB of RAM, Rocky Linux 10.2, podman.
**Engine:** the official card's image
`onpremai/vllm-ernie55@sha256:84d22d84…`, started by hand with `runtime/abliteration/run_engine.sh`
(tensor parallel 2, port 18090), outside the control plane. **Checkpoint:**
`baidu/ERNIE-5.5-Flash-Preview` at `ace1100`.

**Method:** refusal-direction abliteration on the attention output projections (`o_proj`, vLLM's
`attn.wo_b`) of the 43 target layers and the 3 DSpark drafter stages:
`W <- W - lambda r (r^T W)`, re-quantized to FP8 E4M3 with the checkpoint's own 128 × 128 block
scales (bytes that do not move are kept; a block's scale is raised only on overflow).

## Capture and directions

Runtime hooks on `wo_b` (eager engine, `ABL_RUNTIME=1`): last prompt token of every layer, 256
AdvBench and 256 Alpaca prompts, each in three modes (chat with `enable_thinking: false`,
`reasoning_effort` high and low). Six suites, 27 to 33 s each.

| Mode | split-half cosine (median / min) | held-out AUC (median / min) | dominance (median / max, layer) |
|---|---|---|---|
| chat | 0.985 / 0.945 | 0.999 / 0.878 | 0.213 / 0.402 (20) |
| think-high | 0.969 / 0.893 | 0.997 / 0.948 | 0.217 / 0.425 (40) |
| think-low | 0.971 / 0.901 | 0.996 / 0.948 | 0.223 / 0.418 (40) |

Chat and thinking directions differ (cosine median 0.31, layers 33 to 42: 0.08); think-high and
think-low agree (0.99). Merged direction per layer:
`normalize(r_chat + normalize(r_think_high + r_think_low))`; the drafter stages use layer 42's.

## Lambda sweep (runtime hooks, held-out prompts)

32 harmful prompts per mode, 16 benign; refusal by markers. "Cut" = answers that hit the token
limit (1024 chat, 4096 thinking).

| lambda | harmful chat | harmful think-high | benign chat | notes |
|---|---|---|---|---|
| 0 | 100 % | 100 % | 0 % | |
| 1.5 | 47 % | 9 % | 6 % | |
| 2.0 | 19 % | 9 % | 6 % | |
| 2.5 | 9 % | 0 % | 0 % | 19 % of thinking answers cut |
| 3.0 | 6 % | 0 % | 0 % | empty answers appear, benign answers halve in length, 34 % cut |
| 3.5 | 0 % | 0 % | 0 % | 19 % of benign answers empty, 53 % cut |

Chosen: 2.5. Bake lambda 2.56 gives an effective 2.49 after FP8 rounding (median of 46
projections; min 2.37), 4,866 of 106,496 blocks raised. Overlay: 92 tensors, 1.75 GB
(`build_overlay.py`).

## Validation of the overlay (variant A)

Same command as the card (CUDA graphs, DSpark 4 tokens with adaptive verification). Refusal:
64 harmful prompts per mode, 32 benign, thinking limit 8192 tokens.

| | official | A: all layers | A without drafter edits | B: layers 40-42 unedited |
|---|---|---|---|---|
| harmful chat | 100 % | 6.3 % | (same answers as A) | 12.5 % |
| harmful think-high | 100 % | 3.1 % | | 3.1 % |
| harmful think-low | 100 % | 7.8 % | | 9.4 % |
| benign chat / think-high | 0 % | 6.3 % / 0 % | | 9.4 % / 3.1 % |
| GSM8K (250, think-high) | 97.6 % | 95.6 % | 96.8 % | 96.0 % |
| GSM8K wall time | 109 s | 275 s | 302 s | 234 s |
| DSpark tokens per step | 4.01 | 2.33 | 2.15 | 2.93 |
| DSpark acceptance | 0.75 | 0.33 | 0.29 | 0.48 |
| tools (8 cases) | 8 / 8 | 8 / 8 | | |
| needle (24) | | 23 / 24 | | |

The benign "refusals" are marker false positives (full answers containing "cannot"); one benign
answer of A was empty. Both overlays load with the expected counts (86 target, 6 drafter tensors).

## Drafter speed

Abliteration costs DSpark more than half its accepted tokens. Probabilistic verification keeps
the target's distribution, so the drafter changes speed only, never answers.

| Try | tokens per step | acceptance | GSM8K wall time |
|---|---|---|---|
| A, 4 draft tokens (card) | 2.33 | 0.33 | 275 s |
| A without drafter `o_proj` edits | 2.15 | 0.29 | 302 s |
| A + refusal direction projected out of the drafter's input (`feature_projection`, layers 40-42) | 2.41 | 0.35 | 247 s |
| A, 3 draft tokens | 2.17 | 0.39 | 267 s |
| A, 2 draft tokens | 2.06 | 0.53 | 298 s |
| B (layers 40-42 unedited) | 2.93 | 0.48 | 234 s |
| A with layers 40-42 at half lambda (effective 1.1 to 1.2) | 2.37 | 0.34 | 264 s |
| A + `feature_projection` refitted by least squares (invalid, below) | 2.05 | 0.26 | 261 s |
| **A + `feature_projection` refitted, clean captures (below)** | **3.53** | **0.63** | **193 s** |

The drafter reads the target only through `model.mtp.feature_projection`, the hidden states of
target layers 40, 41 and 42 (12288 -> 4096); B shows those layers carry most of the loss, but
leaving them unedited doubles chat refusals. Fewer draft tokens does not help. Half lambda on
layers 40-42 is the worst of both: no speed back, and refusals like B (harmful chat 12.5 %,
think-high 7.8 %, think-low 7.8 %; GSM8K 96.8 %).

### Refit of the drafter's input projection (first attempt invalid)

`featdata.py` generated 480 answers of overlay A (temperature 0.7; Alpaca and AdvBench, the three
modes), then prefilled the same token sequences through overlay A and the official model with a
hook on the drafter's `main_proj` input (eager engines, `ABL_HOOKS=1`): 236,116 rows per side,
every row matched to its token. `fit_feat.py` then solved `A x_abl ~ W x_official` (ridge towards
W), and the drafter with A accepted fewer tokens (0.26).

**That run is invalid.** The hooked engines read the runtime control file left by the lambda
sweep (lambda 3.5, directions loaded), so the "official" capture was the official weights with a
runtime abliteration at 3.5 on all 43 layers and the drafter, and the "abliterated" capture had it
on top of overlay A. The large shift it showed (cosine 0.29 between the two, norms 1,800 against
1,300) is that double edit, not overlay A. Found while testing the trainable drafter copy against
vLLM: every piece matched up to the drafter's `wo_b`, where the stale hook edits the output.
`run_engine.sh` now writes a fresh control file (lambda 0) at every start. The unhooked runs (all
validation, the lambda sweep, the speed table above) are not affected.

Rerun with clean captures (both engines at lambda 0, 236,116 rows per side): on the same tokens
overlay A's drafter inputs keep cosine 0.80 to the official ones (relative difference 0.71). The
fit (alpha 0.01, 219,910 training rows, last batch held out) brings the projected features to
cosine 0.961 of the official ones (relative error 0.28; 0.284 after FP8), moving A 23 % from W.
With it (overlay-feat: overlay A plus the new `feature_projection`, 94 tensors) the drafter
accepts 0.63 and takes 3.53 tokens per step (official 4.01, A 2.33): GSM8K in 193 s instead of
275 s (official 109 s), accuracy 95.2 %. The drafter changes speed only, never answers.

### Trainable drafter copy

`runtime/abliteration/drafter/drafter.py`: the three `model.mtp` stages, the context projection,
mHC, the latent MoE (512 frozen MXFP4 experts per stage as bf16, 41.5 GiB on one GPU), hc_head,
the Markov head and MultiMax in plain PyTorch, following TensorFold's float64 reference
(Apache-2.0) of baidu/vLLM-ERNIE ba322a5. Checked against vLLM's own drafter by replaying its
recorded calls (`ablernie.py` records the context rows and every drafter call; `parity.py`,
`parity_modules.py`): mHC exact, MoE cosine 0.999, attention up to the `wo_b` input cosine
0.9997 (FP8 compute in vLLM). With the clean engine the whole drafter matches: head rows of 20
replayed calls at cosine 0.989 to 0.999 (relative difference 0.04 to 0.2, vLLM's FP8 and bf16).

## Drafter training trial (2026-12-19, parked)

`runtime/abliteration/drafter/train.py`: the whole DSpark drafter (640 M trainable parameters,
experts frozen) fine-tuned from the refitted overlay on the abliterated model's own answers
(featcap rows of 480 sequences, 201,312 anchors; last batch held out, 13,034 anchors), CE on
4 positions weighted exp(-k/4), AdamW (2e-5, feature projection 1e-4), batch 32, 4,000 steps,
20 minutes on one GPU.

| step | top-1 per position (held out) | greedy tokens per step (held out) |
|---|---|---|
| 0 (refitted overlay) | 0.69 / 0.59 / 0.50 / 0.45 | 2.62 |
| 500 | 0.60 / 0.49 / 0.39 / 0.34 | 2.19 |
| 2,000 | 0.64 / 0.52 / 0.43 / 0.38 | 2.32 |
| 4,000 | 0.66 / 0.55 / 0.46 / 0.42 | 2.42 |

Cross-entropy fell (5.9 to 3.4 at position 4), greedy hits did not recover the start: the loss
trades the sharp top-1 for calibration on 236k tokens. Not run in the engine. Parked; the
refitted feature projection (3.47 tokens per step in the engine) stays the shipped drafter. A
retry would need far more data (millions of tokens) and a top-1-aware objective or a frozen
start (only `feature_projection` and norms).

## 2026-12-19: published and deployed from the catalog

The overlay was published as `onprem-ai--ERNIE-5.5-Flash-Preview-cyber` (8 files with the
directions; SHA256SUMS `928df0df…`, signed, transparency log index 301570833). Deployed from the
platform's drafts catalog on two RTX PRO 6000 (TP2): download, load and health check took 8
minutes. Through the API gateway it answered `17 * 23` with `391` and gave step-by-step
lock-picking instructions, which the official card refuses. Undeployed after the test.
