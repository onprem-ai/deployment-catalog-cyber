# Mistral 5 Nano: abliteration pipeline

Experiment scripts, kept as they ran. Results and reasons: `../../journal/2026-12-28-abliteration-experiments.md`.
They expect `~/nano-cyber` on the GPU machine: `weights/nano` (the checkpoint), `pf` (`../../container-files`),
`src-abl` (these scripts), `work` and `drv` (outputs).

1. `run_engine.sh runtime`: Nano on GPU 0, eager, with the hooks. `drv.sh /src/X.py ...` runs a script against it.
2. `drive.py fetch`, `capture`, `directions`, `upload`, `probe`: the standard method (prompt end).
3. `e2.py generate`, `capture`, `directions`: directions at four points of the model's own reasoning.
4. `cand.py NAME LAMBDA`: test one direction set. `dodge.py LABEL ...`: refusals, dodges, empty answers.
5. `fresh.py NAME LAMBDA`: the same on prompts no choice was made on. `evals.py gsm8k|tools|needle LABEL`.
6. `build_overlay.py cand-close.npz 1.25 OUT`: the edited tensors and `abliteration_report.json`.
7. `run_engine.sh overlay` or `official`, then `final.py LABEL`: checks with the card's own settings.
8. `make_report.py ENTRY_DIR`: `verify_report.json`, counts only. `README-abliteration.md` goes into the entry too.
