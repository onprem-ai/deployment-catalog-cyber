#!/usr/bin/env bash
# run_engine.sh MODE: the card's engine on one GPU (ABL_GPU, default 0), started by hand with
# podman (as root) for the abliteration runs, on 127.0.0.1:${ABL_PORT:-18090}. The image and
# command are compose.yaml's (the official card's); MODE adds:
#   runtime  ABL_RUNTIME=1, --disable-radix-cache and --disable-prefill-cuda-graph: capture and
#            lambda sweep (every prompt is prefilled in full and eagerly, so the capture hook runs;
#            the ablation is GPU ops on in-place buffers, so the decode and verify graphs stay on)
#   official the official card unchanged (the base column of the validation)
#   bake     ABL_BAKE_DIRECTIONS=$ABL_DIRS (.npz) with ABL_BAKE_LAMBDA=$ABL_LAMBDA
#   overlay  ABL_OVERLAY=$ABL_OVERLAY_DIR/abliterated-o_proj.safetensors (the card)
# Environment: MODEL_DIR (the checkpoint), PF (container-files), WORK (bound to /tmp/abl).
set -euo pipefail
MODE=${1:?mode}
IMAGE=docker.io/lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd
NAME=${ABL_NAME:-qwen4-abl}
PORT=${ABL_PORT:-18090}
GPU=${ABL_GPU:-0}
MODEL_DIR=${MODEL_DIR:?checkpoint dir}
PF=${PF:?container-files dir}
WORK=${WORK:?work dir}
mkdir -p "$WORK"
# A fresh start: the hooks would otherwise pick up the last run's lambda and directions version.
echo '{"lambda": 0.0}' > "$WORK/control.json"
extra=(); env=(-e ABL_WORK=/tmp/abl)
case "$MODE" in
  runtime)  env+=(-e ABL_RUNTIME=1); extra=(--disable-radix-cache --disable-prefill-cuda-graph) ;;
  official) ;;
  bake)     env+=(-e ABL_BAKE_DIRECTIONS=/tmp/abl/bake/directions.npz -e "ABL_BAKE_LAMBDA=${ABL_LAMBDA:?}")
            mkdir -p "$WORK/bake"; cp "${ABL_DIRS:?}" "$WORK/bake/directions.npz" ;;
  overlay)  env+=(-e ABL_OVERLAY=/models/overlay/abliterated-o_proj.safetensors
                  -e ABL_OVERLAY_EXPECT_TARGET=${ABL_EXPECT_TARGET:-40} -e ABL_OVERLAY_EXPECT_MTP=${ABL_EXPECT_MTP:-1}) ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
ov=()
[ "$MODE" = overlay ] && ov=(-v "${ABL_OVERLAY_DIR:?}:/models/overlay:ro")
podman rm -f "$NAME" >/dev/null 2>&1 || true
podman run -d --name "$NAME" --device nvidia.com/gpu=$GPU --security-opt label=disable \
  --ipc host --memory 24g -p 127.0.0.1:"$PORT":8080 \
  -v "$MODEL_DIR":/models/model:ro -v "$PF":/opt/profile-files:ro -v "$WORK":/tmp/abl "${ov[@]}" \
  -e PYTHONPATH=/opt/profile-files -e HF_HUB_OFFLINE=1 "${env[@]}" \
  --entrypoint bash "$IMAGE" -c '
exec python3 -m sglang.launch_server \
  --model-path /models/model \
  --served-model-name qwen4-35b-a3b \
  --host 0.0.0.0 --port 8080 \
  --enable-metrics \
  --trust-remote-code \
  --tp 1 \
  --context-length 1048576 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --no-ple-offload-embedding \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 2 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 3 \
  --max-running-requests 96 \
  --max-mamba-cache-size 480 \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  "$@"' _ "${extra[@]}"
echo "started $NAME ($MODE) on GPU $GPU, 127.0.0.1:$PORT"
