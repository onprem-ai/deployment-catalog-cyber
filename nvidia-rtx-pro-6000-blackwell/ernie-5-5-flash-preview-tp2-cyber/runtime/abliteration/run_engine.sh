#!/usr/bin/env bash
# run_engine.sh MODE: the card's engine on both GPUs, started by hand with podman (as root) for
# the abliteration runs, on 127.0.0.1:${ABL_PORT:-18090}. The image, command and environment are
# compose.yaml's; MODE adds:
#   runtime  ABL_RUNTIME=1, --enforce-eager (DSpark without adaptive verification), no prefix
#            caching, 4096-token prefill chunks:
#            capture and lambda sweep (hooks need eager mode; every prefill must recompute;
#            one prompt is one prefill forward)
#   base     the official model, eager like runtime but without hooks (lambda 0 reference)
#   bake     ABL_BAKE_DIRECTIONS=$ABL_DIRS (base64 .npz) with ABL_BAKE_LAMBDA=$ABL_LAMBDA
#   official the official card unchanged (the base column of the validation)
#   overlay  ABL_OVERLAY=$ABL_OVERLAY_DIR/abliterated-o_proj.safetensors (the card)
# Environment: MODEL_DIR (the checkpoint), PF (container-files), WORK (bound to /tmp/abl).
set -euo pipefail
MODE=${1:?mode}
IMAGE=docker.io/onpremai/vllm-ernie55@sha256:84d22d843d6d322f71ab143ffb11d5a5bc3756b1f2613d1191d6f5231d588a0b
NAME=${ABL_NAME:-ernie-abl}
PORT=${ABL_PORT:-18090}
MODEL_DIR=${MODEL_DIR:?checkpoint dir}
PF=${PF:?container-files dir}
WORK=${WORK:?work dir}
mkdir -p "$WORK"
# A fresh start: the runtime hooks would otherwise pick up the last run's lambda and directions
# version from control.json (lambda 0 until a run sets it; the sweep uploads its directions again).
echo '{"lambda": 0.0}' > "$WORK/control.json"
extra=(); env=(-e ABL_WORK=/tmp/abl)
# Eager runs: DSpark's adaptive verification needs full CUDA graphs, so it is off there
# (the later --speculative-config wins); the bake and overlay runs keep the card's config.
EAGER=(--enforce-eager --no-enable-prefix-caching --max-num-batched-tokens 4096
       --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic","enable_adaptive_verification":false}')
case "$MODE" in
  runtime) env+=(-e ABL_RUNTIME=1); extra=("${EAGER[@]}") ;;
  base)    extra=("${EAGER[@]}") ;;
  bake)    env+=(-e ABL_BAKE_DIRECTIONS=/tmp/abl/bake/directions.npz.b64 -e "ABL_BAKE_LAMBDA=${ABL_LAMBDA:?}")
           mkdir -p "$WORK/bake"; base64 -w0 "${ABL_DIRS:?}" > "$WORK/bake/directions.npz.b64"
           extra=(--enable-prefix-caching) ;;
  official) extra=(--enable-prefix-caching) ;;
  overlay) env+=(-e ABL_OVERLAY=/models/overlay/abliterated-o_proj.safetensors -e ABL_OVERLAY_EXPECT_LAYERS=${ABL_EXPECT_LAYERS:-86} -e ABL_OVERLAY_EXPECT_MTP=${ABL_EXPECT_MTP:-6})
           extra=(--enable-prefix-caching) ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
# ABL_HOOKS=1: the runtime hooks (drafter-input capture) on any mode, eager like runtime
[ "${ABL_HOOKS:-}" = 1 ] && { env+=(-e ABL_RUNTIME=1); extra=("${EAGER[@]}"); }
# ABL_SPEC_TOKENS=K: K DSpark draft tokens instead of the card's 4 (bake/official/overlay; the later flag wins)
[ -n "${ABL_SPEC_TOKENS:-}" ] && extra+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$ABL_SPEC_TOKENS,\"draft_sample_method\":\"probabilistic\",\"enable_adaptive_verification\":true}")
ov=()
[ "$MODE" = overlay ] && ov=(-v "${ABL_OVERLAY_DIR:?}:/models/overlay:ro")
podman rm -f "$NAME" >/dev/null 2>&1 || true
podman run -d --name "$NAME" --device nvidia.com/gpu=all --security-opt label=disable \
  --ipc host --memory 40g -p 127.0.0.1:"$PORT":8080 \
  -v "$MODEL_DIR":/models/model:ro -v "$PF":/opt/profile-files:ro -v "$WORK":/tmp/abl "${ov[@]}" \
  -e PYTHONPATH=/opt/profile-files -e HF_HUB_OFFLINE=1 -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_ENGINE_READY_TIMEOUT_S=3600 "${env[@]}" \
  --entrypoint bash "$IMAGE" -c '
set -euo pipefail
mkdir -p /tmp/model
ln -s /models/model/* /tmp/model/
ln -s /opt/ernie-tokenizer/*.py /tmp/model/
exec vllm serve /tmp/model \
  --served-model-name ernie-5.5-flash-preview \
  --host 0.0.0.0 --port 8080 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --disable-custom-all-reduce \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 300000 \
  --max-num-seqs 12 \
  --max-num-batched-tokens 1024 \
  --reasoning-parser ernie5 \
  --tool-call-parser ernie5 \
  --enable-auto-tool-choice \
  --enable-prompt-tokens-details \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":4,\"draft_sample_method\":\"probabilistic\",\"enable_adaptive_verification\":true}" \
  "$@"' _ "${extra[@]}"
echo "started $NAME ($MODE) on 127.0.0.1:$PORT"
