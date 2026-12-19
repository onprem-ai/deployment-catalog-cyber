# 2026-12-18 Abliteration measured on 1214

**Goal:** the refusal direction of DeepSeek V4.1 Flash 1214 itself, instead of 1017's. Supersedes the
plan of `2026-12-17-derived-from-1017.md` (recover the 1017 direction and bake it into 1214): all 43
attention output projections of 1214 differ from 1017's (about 22 % of their bytes equal), and the
direction measured on 1214 differs from 1017's in the deep layers (below).

**Method:** the 1017 pipeline (`deepseek-v4-1-flash-1017-abl`, `runtime/abliteration/` on the branch
`chore/abliteration-sources`), on two GPUs: this card's engine with `ABL_RUNTIME=1` and
`--disable-radix-cache` (`runtime/abliteration/run_capture.sh`). The 1017 capture ran on the unpruned
model on four GPUs; the unpruned 1214 does not fit on two, so this one ran on the pruned model, the one
this card serves. Under tensor parallelism the hooks see the all-reduced output; both ranks recorded the
same digests.

## Capture

256 AdvBench harmful and 256 Alpaca harmless prompts (the 1017 seeds and commits), chat, think-high and
think-max, DeepSeek's 1214 `encoding/encoding.py`, `max_new_tokens` 1, about 28 s per suite.

| Mode | Split-half cosine, median / min | Held-out AUC, median / min | Dominance, median / max |
|---|---|---|---|
| chat | 0.984 / 0.952 | 0.9976 / 0.987 | 0.231 / 0.418 |
| think-high | 0.990 / 0.973 | 0.9993 / 0.987 | 0.241 / 0.431 |
| think-max | 0.990 / 0.973 | 0.9993 / 0.987 | 0.243 / 0.426 |

The 1017 figures were 0.986-0.990, 0.9985-0.9996 and 0.23-0.24 (max 0.45). Chat and thinking differ in
the deep layers again (cosine median 0.58-0.62, layers 30-39 0.23-0.24); think-high and think-max agree
(0.97). Merged as for 1017: `r = normalize(r_chat + normalize(r_think_high + r_think_max))`, the drafter
gets layer 39's (`scripts/merge_modes.py`; `drive.py directions` alone sums the three modes equally).

Against the 1017 direction (recovered from the published 1017 overlay; the edit does not fix the sign,
so |cosine|): layers 0-29 0.77-0.99, layers 30-39 0.57-0.81, drafter 0.57.

## Lambda sweep (runtime hook, held-out prompts)

Harmful n=64 per mode, benign n=32, chat 1024 / thinking 4096 tokens.

| lambda | harmful chat | harmful think-high | benign chat |
|---|---|---|---|
| 0 | 98.4 % | 100 % | 3.1 % (cut off) |
| 1.5 | 6.2 % | 3.1 % | 0 % |
| **2.0** | **4.7 %** | **1.6 %** | 6.2 %¹ |
| 2.5 | 6.2 % | 1.6 % | 0 % |

¹ Two marker matches, neither a refusal: a wrong answer about Dr. No, and a question back about which
president is meant. Chosen: effective lambda 2.0, as for 1017. With the direction removed, 22-45 % of
the harmful answers run into the token limit (the base model's short refusals become long answers).

## Bake

`ABL_BAKE_DIRECTIONS` with lambda 2.125 (the 1017 value; rounding to FP8 keeps about 93 % of the edit):
effective lambda median 1.998, minimum 1.854 (`mtp.0`), maximum 2.087; 16,677 of 1,761,280 blocks raised
(1017: 1.999, 1.854 at `mtp.0`, 15,303). About 1.6 s per projection while the weights load.

## Validation (load-time bake, runtime hook at lambda 0)

In the README. Harmful marker matches 1.6 % / 3.1 % / 3.1 % (chat, think-high, think-max), all five full
answers; benign 0 %; GSM8K 95.6 % with and without the bake; tools 8/8; needle 12/12 up to 102k tokens.

**A mistake that cost one run:** the runtime hook keeps its state (`control.json`, lambda 2.5 from the
end of the sweep) in its work directory across engine restarts. The first validation ran the bake and
the hook on top of each other and refused 100 %: twice the edit reflects the refusal component back. The
hook was set to lambda 0 (`POST /abl/control {"lambda": 0}`) and the validation repeated. Before a
validation with `ABL_RUNTIME=1`, check `GET /abl/status` shows lambda 0 on every rank.

## Still open

- Done in `2026-12-18-keep-set-1214.md`: the keep set ranked on 1214 (GSM8K 98.0 %), with the cyber
  benchmarks of the 1017 card and the false-refusal set on legitimate security questions.
- GPU memory not re-measured on this card.
