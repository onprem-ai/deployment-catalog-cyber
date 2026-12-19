# DeepSeek V4.1 Flash 1214: abliteration pipeline

Builds OnPrem AI model storage `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber` from DeepSeek's
`deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaad349c28fa53ee02584ff0b48c1728522`: an **overlay**
of the 86 edited `wo_b` tensors (see the card README). The method and its gates are in
[`docs/abliteration.md`](../../../../docs/abliteration.md); the scripts are the 1017 card's
(`deepseek-v4-1-flash-1017-cyber/runtime/abliteration/`) with the 1214 revision and the rank count as a
setting (`ABL_RANKS`). `container-files/abl41.py` of the card provides the hooks (`ABL_RUNTIME=1`), the
load-time edit (`ABL_BAKE_DIRECTIONS`, `ABL_BAKE_LAMBDA`) and the overlay loader (`ABL_OVERLAY`).

## Files

- `start_engine.sh`: the official card's engine in its image with the hooks, on four GPUs of a rented
  machine (`capture`, `bake-capture`).
- `run_abliteration.sh`: the run order below, one logged step after another.
- `scripts/fetch_inputs.py`: AdvBench and Alpaca (the 1017 commits), GSM8K, DeepSeek's 1214
  `encoding.py`, the weight index and the 86 original `wo_b` tensors (HTTP range requests, 1.7 GB).
- `scripts/drive.py`: `capture`, `directions`, `upload`, `probe LABEL LAMBDA ...` (held-out refusal probe;
  a negative lambda skips the runtime hook, for an edited model).
- `scripts/merge_modes.py`: the bake direction `r = normalize(r_chat + normalize(r_think_high + r_think_max))`
  and the drafter's (layer 39's), from the per-mode directions.
- `scripts/evals.py`: `gsm8k`, `needle`, `tools`, each with DSpark acceptance.
- `scripts/build_overlay.py DIRECTIONS LAMBDA OUT`: the overlay file and `abliteration_report.json`.

## Run order

1. `run_abliteration.sh`: capture (256 harmful and 256 harmless prompts in chat, think-high and think-max),
   directions and gates, lambda sweep with the runtime hook, the load-time edit at 2.125, validation.
2. `build_overlay.py out/directions-full.npz 2.125 overlay` **with torch 2.13.0**, the engine image's
   version: the edit's float64 sums round differently in other versions (torch 2.16 changes a few bytes
   of every tensor), and the hashes would no longer match the validated engine's log. Compare every
   tensor's `weight_sha256` and `scale_sha256` in `abliteration_report.json` with the engine log's
   `[abl41] bake ...` lines.
3. Into the overlay directory: `directions.npz` (= `out/directions-full.npz`, with the per-mode
   directions), `directions_stats.json`, `verify_report.json`, `README-abliteration.md`, DeepSeek's
   `LICENSE` and `README.md`. Publish with the License Server's `upload_file_set.py publish`.
