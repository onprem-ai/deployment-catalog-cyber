#!/usr/bin/env bash
# The abliteration of the full 1214 on four GPUs, one step after another (from /work, with scripts/ and
# start_engine.sh there); each step logs to /work/logs/<step>.log, the progress to /work/pipeline.log.
set -uo pipefail
cd /work; mkdir -p logs abl-full/out
log() { echo "$(date '+%F %T') $*" | tee -a /work/pipeline.log; }
step() { local name=$1; shift; log "start $name"; if "$@" > logs/$name.log 2>&1; then log "done $name"; else log "FAILED $name (see logs/$name.log)"; exit 1; fi; }
export ABL_URL=http://127.0.0.1:18080 ABL_WORK_DIR=/work/abl-full ABL_DRIVE_DIR=/work/scripts ABL_RANKS=4 ABL_CONCURRENCY=16 ABL_MODE=think-high
ctl() { curl -sf -m 30 -X POST -H 'Content-Type: application/json' -d "$1" $ABL_URL/abl/control; }

step fetch python3 scripts/fetch_inputs.py
step engine-capture ./start_engine.sh capture
step capture python3 scripts/drive.py capture
step directions bash -c "python3 scripts/drive.py directions && python3 scripts/merge_modes.py && cp abl-full/out/directions.npz abl-full/out/directions-full.npz"
step sweep bash -c "python3 scripts/drive.py upload 1 && for L in 0 1.5 2.0 2.5; do python3 scripts/drive.py probe rt_lam\$L \$L; done"
step engine-bake ./start_engine.sh bake-capture
# the runtime hook keeps its last lambda across restarts: set it to 0 before validating the bake
step hook-off ctl '{"lambda": 0}'
step validate-probe python3 scripts/drive.py probe abl -1 64 32 harmful-chat,harmful-think-high,harmful-think-max,benign-chat,benign-think-high
step validate-tools python3 scripts/evals.py tools abl
step validate-gsm8k python3 scripts/evals.py gsm8k abl
step validate-needle python3 scripts/evals.py needle abl
