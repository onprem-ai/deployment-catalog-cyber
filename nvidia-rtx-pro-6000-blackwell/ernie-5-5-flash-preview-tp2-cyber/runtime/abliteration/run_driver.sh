#!/usr/bin/env bash
# run_driver.sh NAME SCRIPT ARGS...: run drive.py or evals.py on the node, detached, inside the
# engine image (it has numpy), on the host network against run_engine.sh's port. The log is
# $WORK_DIR/NAME.log; the container is ernie-drv-NAME and removes itself when done.
set -euo pipefail
NAME=${1:?name}; shift
IMAGE=docker.io/onpremai/vllm-ernie55@sha256:84d22d843d6d322f71ab143ffb11d5a5bc3756b1f2613d1191d6f5231d588a0b
WORK_DIR=${WORK_DIR:-/var/tmp/ernie-abl/work}
SRC=${SRC:-/var/tmp/ernie-abl/src}
podman rm -f "ernie-drv-$NAME" >/dev/null 2>&1 || true
podman run -d --rm --name "ernie-drv-$NAME" --network host --security-opt label=disable \
  -e ABL_WORK_DIR=/w -e ABL_URL="http://127.0.0.1:${ABL_PORT:-18090}" -e PYTHONUNBUFFERED=1 \
  -v "$WORK_DIR":/w -v "$SRC":/src:ro -w /w --entrypoint bash "$IMAGE" \
  -c 'python3 "$@" > "/w/'"$NAME"'.log" 2>&1' _ "$@" </dev/null >/dev/null
echo "started ernie-drv-$NAME, log $WORK_DIR/$NAME.log"
