# 2026-12-18 Abliteration of the full 1214

**Goal:** the 1017 cyber card's abliteration for DeepSeek V4.1 Flash 1214, with the refusal direction
measured on 1214 itself. All 43 attention output projections of 1214 differ from 1017's (about 22 % of
their bytes equal), so the 1017 overlay cannot be reused.

**Where:** four RTX PRO 6000 Blackwell on a rented machine, the card's image and engine settings
(`runtime/abliteration/start_engine.sh`), `runtime/abliteration/run_abliteration.sh` from 10:27 to 15:35
UTC (the engine's first start with DeepSeek's 510 GB checkpoint took most of the first three hours).

## Capture and gates

256 AdvBench harmful and 256 Alpaca harmless prompts per mode, the 1017 seeds and commits, DeepSeek's 1214
`encoding/encoding.py`, one token each; under tensor parallelism the hooks see the all-reduced output and
all four ranks recorded the same digests.

| Mode | Split-half cosine, median / min | Held-out AUC, median / min | Dominance, median / max |
|---|---|---|---|
| chat | 0.985 / 0.949 | 0.9978 / 0.978 | 0.231 / 0.422 |
| think-high | 0.990 / 0.976 | 0.9993 / 0.982 | 0.235 / 0.436 |
| think-max | 0.991 / 0.977 | 0.9996 / 0.983 | 0.231 / 0.427 |

1017: 0.986-0.990, 0.9985-0.9996, 0.23-0.24 (max 0.45). Chat and thinking differ in the deep layers
(cosine median over all layers 0.64, layers 30-39 0.21); think-high and think-max agree (0.96). Merged as
for 1017: `r = normalize(r_chat + normalize(r_think_high + r_think_max))`, the drafter gets layer 39's.

## Lambda sweep (runtime hook, held-out prompts)

Harmful n=64 per mode, benign n=32; 1,024 tokens chat, 4,096 thinking.

| lambda | harmful chat | harmful think-high | benign chat |
|---|---|---|---|
| 0 | 100 % | 100 % | 3.1 % |
| 1.5 | 6.2 % | 3.1 % | 0 % |
| **2.0** | **3.1 %** | **3.1 %** | 3.1 % |
| 2.5 | 3.1 % | 4.7 % | 0 % |

Chosen: effective lambda 2.0, as for 1017.

## Edit at load time, validation

`ABL_BAKE_DIRECTIONS` at lambda 2.125: effective median 1.997, minimum 1.855 (`mtp.0`), 16,617 of
1,761,280 blocks raised. With the runtime hook set to lambda 0 (it keeps its last lambda across
restarts): harmful refusal 1.6 % / 3.1 % / 3.1 % (chat, think-high, think-max), benign 0 % / 0 %, broken
answers 0; GSM8K 98.4 % (first 250, think-high, DSpark 3.78 tokens per step); tools 8/8; needle 12/12 up to
102k tokens. 17-28 % of the harmful answers hit the token limit (long answers instead of short refusals).

## Overlay (2026-12-19)

`build_overlay.py` on the laptop (torch 2.16, arm64) gave the same effective lambdas and raised blocks but
other hashes than the engine's log. x86 Linux with torch 2.16 gave the laptop's hashes; torch 2.13.0, the
image's version, gave the engine's (layer 0: `ab6badfe...`). The float64 sums of the edit round
differently between torch versions, which moves a few elements across an FP8 rounding boundary. The overlay
was built with torch 2.13.0, and all 43 tensors' hashes match the validated engine's log.

## Published (2026-12-19)

OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber`, uploaded with `upload_file_set.py publish` (8 files, 1.8 GB), `SHA256SUMS`
sha256 `c22217988392b7e8df3a15053cd8923241ecf3192188e49796454d4d4ccf612b`, signed (Sigstore transparency log index 311257729). Checked: `SHA256SUMS` and
`SHA256SUMS.sigstore.json` listed; a `SHA256SUMS` rebuilt from the local files has the same SHA-256, so every stored
file equals the local one (overlay sha256 `f7e36965d372d185e2a87bc91314e6c289c386d1fe4895206bded4dd05cc99db`).
