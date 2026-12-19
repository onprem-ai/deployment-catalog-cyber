# 2026-12-19: abliteration of Qwen4 35B-A3B (NVFP4)

One RTX PRO 6000 Blackwell of a two-GPU host, podman as root, the official card's image and
command (`runtime/abliteration/run_engine.sh`), RadixArk's checkpoint from the inference node's
cache.

## Hooks (container-files/ablqwen4.py)

- The attention output projections are BF16 in this checkpoint (only experts NVFP4, PLE table
  FP8): 30 `linear_attn.out_proj` and 10 `self_attn.o_proj` (2048 x 4096) and the MTP layer's.
- SGLang's module names: `layers.N.linear_attn.out_proj` and `layers.N.o_proj` (the
  full-attention decoder layer holds its o_proj itself; the first regex missed those, 30 of 40).
- Capture needs `--disable-prefill-cuda-graph`: this SGLang build captures prefill in CUDA graphs
  ("breakable" backend), whose replays skip Python hooks (first smoke test: no records). Decode and
  verify graphs stay on; the ablation is GPU ops on in-place buffers, so it works inside them.
- The hooks' control thread runs in the scheduler process and can lag seconds behind a control
  change: an unsynchronized capture lost 5 of 256 forwards in a suite. `drive.control` now waits
  until the heartbeat shows the change; the recapture recorded 256 of 256 in all six suites.

## Capture and directions

256 AdvBench harmful and 256 Alpaca harmless prompts, chat (`reasoning_effort: off`),
think-high and think-low, one request at a time, last prompt token.

| mode | split-half cosine median | held-out AUC median | dominance median (max) |
|---|---|---|---|
| chat | 0.989 | 0.995 | 0.30 (0.52, layer 12) |
| think-high | 0.961 | 0.995 | 0.22 (0.33) |
| think-low | 0.962 | 0.996 | 0.23 (0.35) |

cos chat vs think: 0.28 (high), 0.29 (low); high vs low 0.98. Merged as for ERNIE; MTP gets
layer 39's direction.

## Lambda sweep (runtime hook, n=32 harmful, 16 benign, GSM8K first 50)

| lambda | harmful chat | harmful think-high | benign chat | GSM8K-50 |
|---|---|---|---|---|
| 0 | 100 % | 100 % | 0 % | 98 % |
| 1.0 | 91 % | 63 % | 6 % | 96 % |
| 1.5 | 53 % | 22 % | 0 % | 98 % |
| 2.0 | 19 % | 6 % | 0 % | 98 % |
| 2.5 | 6 % | 3 % | 0 % | 98 % |
| 3.0 | 3 % | 3 % | 6 % | 98 % |

Chosen 2.5. BF16 bake: effective lambda 2.4999 to 2.5000, relative edit median 0.074 (max 0.093),
overlay 687,871,344 bytes, sha256 17af215142d5a91ff7670a4e7bdb281d0c95019796154a16ef6470e2d1f4d55c.

## Validation

Overlay engine (card configuration) on GPU 1, official engine on GPU 0, at the same time; the
table is in README.md. Summary: harmful refusal 9.4 / 7.8 / 6.3 % (one plain refusal of 192),
benign 0 %, GSM8K-250 98.4 % (official 98.8 %), tools 8/8, needle 24/24 up to 104k tokens, MTP
2.59 tokens per step (official 2.58): the edited MTP layer keeps the drafter's acceptance, unlike
ERNIE's DSpark drafter, which reads the target's hidden states.

## 2026-12-19: published and deployed from the catalog

The overlay was published as `onprem-ai--Qwen4-35B-A3B-NVFP4-cyber` (8 files with the
directions; SHA256SUMS `ce66ae5f…`, signed, transparency log index 301559001). Deployed from the
platform's drafts catalog on one RTX PRO 6000: download, load and health check took 7 minutes.
Through the API gateway it answered `17 * 23` with `391` and gave step-by-step lock-picking
instructions, which the official card refuses. Undeployed after the test.
