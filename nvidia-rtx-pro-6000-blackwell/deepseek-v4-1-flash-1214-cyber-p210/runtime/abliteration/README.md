# Abliteration of the pruned 1214 cyber model

The refusal direction (`r [40, 5120]`, `r_draft [5120]`), measured on the pruned 1214 model, published in the
overlay `onprem-ai--DeepSeek-V4.1-Flash-1214-cyber-p210` as `directions.npz` together with the edited tensors. The method is the 1017 one (`deepseek-v4-1-flash-1017-cyber`, `runtime/abliteration/`,
with `docs/abliteration.md`); the scripts here are its `drive.py`
and `evals.py` with the rank count as a setting (`ABL_RANKS`, 2 here), plus:

- `run_capture.sh`: this card's engine with `ABL_RUNTIME=1` and `--disable-radix-cache`, run with podman on a
  node whose platform service is stopped (`BAKE=1`: the load-time bake for the validation).
  `container-files/sitecustomize.py` chains `abl41.py`'s runtime hooks and routes after the expert pruning.
- `scripts/fetch_inputs_1214.py`: AdvBench, Alpaca and GSM8K at the 1017 commits, DeepSeek's 1214 `encoding.py`.
- `scripts/merge_modes.py`: the bake direction from the three per-mode directions, as the 1017 bake merged them.
- `scripts/build_overlay.py DIRECTIONS LAMBDA OUT`: the overlay file and `abliteration_report.json`.

Run order, with `scripts/`, `profile-files/` (this card's `container-files/`) and `work/` in `WORK_DIR`:

1. `ABL_WORK_DIR=$WORK_DIR/work scripts/fetch_inputs_1214.py`; `run_capture.sh`.
2. In the container: `drive.py capture`, `drive.py directions`, `merge_modes.py`.
3. `drive.py upload 1`, then `drive.py probe rt_lam<L> <L>` for lambda 0, 1.5, 2.0, 2.5.
4. `BAKE=1 run_capture.sh`, **set the hook to lambda 0** (`POST /abl/control {"lambda": 0}`; it keeps its last
   lambda across restarts), then `drive.py probe abl -1 64 32 harmful-chat,harmful-think-high,harmful-think-max,benign-chat,benign-think-high`
   and `evals.py tools|gsm8k|needle abl`.

5. `build_overlay.py work/out/directions.npz 2.125 overlay` **with torch 2.13.0**, the engine image's version (other
   versions round the edit's float64 sums differently and change a few bytes of every tensor). Into the overlay
   directory: `directions.npz`, `directions_stats.json`, `verify_report.json`, `README-abliteration.md`,
   DeepSeek's `LICENSE` and `README.md`; publish with the License Server's `upload_file_set.py publish`.

Results: `journal/2026-12-18-abliteration.md`.
