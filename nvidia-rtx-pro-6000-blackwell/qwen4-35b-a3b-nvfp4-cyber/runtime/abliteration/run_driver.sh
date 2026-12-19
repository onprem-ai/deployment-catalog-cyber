#!/usr/bin/env bash
# run_driver.sh NAME SCRIPT ARGS...: run drive.py or evals.py on the node, detached, inside the
# engine image (it has numpy), on the host network against run_engine.sh's port. The log is
# $WORK_DIR/NAME.log; the container is qwen4-drv-NAME and removes itself when done.
set -euo pipefail
NAME=${1:?name}; shift
IMAGE=docker.io/lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
WORK_DIR=${WORK_DIR:-/var/tmp/qwen4-abl/work}
SRC=${SRC:-/var/tmp/qwen4-abl/src}
podman rm -f "qwen4-drv-$NAME" >/dev/null 2>&1 || true
podman run -d --rm --name "qwen4-drv-$NAME" --network host --security-opt label=disable \
  -e ABL_WORK_DIR=/w -e ABL_URL="http://127.0.0.1:${ABL_PORT:-18090}" -e PYTHONUNBUFFERED=1 \
  -v "$WORK_DIR":/w -v "$SRC":/src:ro -w /w --entrypoint bash "$IMAGE" \
  -c 'python3 "$@" > "/w/'"$NAME"'.log" 2>&1' _ "$@" </dev/null >/dev/null
echo "started qwen4-drv-$NAME, log $WORK_DIR/$NAME.log"
