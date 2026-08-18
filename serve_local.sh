#!/usr/bin/env bash
# Bring up the two local vLLM servers this pipeline talks to.
#
#   ./serve_local.sh start          # both, wait until /health answers
#   ./serve_local.sh start text     # text model only
#   ./serve_local.sh start vision   # vision model only
#   ./serve_local.sh status
#   ./serve_local.sh stop
#   ./serve_local.sh logs text
#
# Both expose an OpenAI-compatible API, so llm.py / vision.py only need a
# base_url swap to move between Groq and local inference.
#
#   text    openai/gpt-oss-120b        1 GPU  (MXFP4, ~63 GB)   port 8101
#   vision  Qwen/Qwen3-VL-32B-Instruct 2 GPUs (bf16,  ~64 GB)   port 8102
#
# GPU picking: TEXT_GPUS / VISION_GPUS override the defaults, which skip GPU 0
# because it is usually already occupied on this box.

set -uo pipefail

#export HF_HOME=/opt/dlami/nvme/hf_models
#export HF_HUB_CACHE=/opt/dlami/nvme/hf_models
#export VLLM_CACHE_ROOT=/opt/dlami/nvme/hf_models/.vllm_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # weights are already local
export TOKENIZERS_PARALLELISM=false

PY=/fsx/aamod.thakur/Software/pip_env/bin/python
LOGDIR=/opt/dlami/nvme/hf_models/logs
mkdir -p "$LOGDIR" "$VLLM_CACHE_ROOT"

TEXT_MODEL=${TEXT_MODEL:-openai/gpt-oss-120b}
TEXT_PORT=${TEXT_PORT:-8101}
TEXT_GPUS=${TEXT_GPUS:-1}
TEXT_LEN=${TEXT_LEN:-65536}

VISION_MODEL=${VISION_MODEL:-Qwen/Qwen3-VL-32B-Instruct}
VISION_PORT=${VISION_PORT:-8102}
VISION_GPUS=${VISION_GPUS:-2,3}
VISION_LEN=${VISION_LEN:-32768}
# Cap image tokens per figure. A dense rank matrix needs a lot of them; 4096 at
# 28x28 px/token covers ~1600x1600, which is what figures.py upscales to.
VISION_MAX_PIXELS=${VISION_MAX_PIXELS:-3211264}

n_gpus() { tr ',' '\n' <<<"$1" | grep -c . ; }

# Resolve a repo id to its on-disk snapshot directory.
#
# We pass the *path* to vLLM rather than the repo id: download_models.sh skips
# the repos' non-vLLM extras (gpt-oss's metal/ and original/ dirs are another
# ~65 GB of weights in other formats), and huggingface_hub then treats the
# snapshot as "incomplete" and refuses to serve it offline. Loading from the
# path bypasses that check; --served-model-name keeps the API name clean.
resolve() {
    local repo=$1 dir
    dir=$(ls -d "$HF_HUB_CACHE/models--${repo//\//--}/snapshots/"*/ 2>/dev/null | head -1)
    if [[ -z "$dir" || ! -f "$dir/config.json" ]]; then
        echo "ERROR: $repo not in $HF_HUB_CACHE - run ./download_models.sh" >&2
        return 1
    fi
    echo "${dir%/}"
}

start_text() {
    if curl -sf "http://127.0.0.1:$TEXT_PORT/health" >/dev/null 2>&1; then
        echo "text: already up on $TEXT_PORT"; return
    fi
    local path; path=$(resolve "$TEXT_MODEL") || return 1
    echo "text: starting $TEXT_MODEL on GPU(s) $TEXT_GPUS, port $TEXT_PORT"
    CUDA_VISIBLE_DEVICES="$TEXT_GPUS" setsid nohup "$PY" -m vllm.entrypoints.openai.api_server \
        --model "$path" \
        --served-model-name "$TEXT_MODEL" \
        --port "$TEXT_PORT" \
        --host 127.0.0.1 \
        --tensor-parallel-size "$(n_gpus "$TEXT_GPUS")" \
        --max-model-len "$TEXT_LEN" \
        --gpu-memory-utilization 0.90 \
        --async-scheduling \
        > "$LOGDIR/text.log" 2>&1 < /dev/null &
    echo "$!" > "$LOGDIR/text.pid"
}

start_vision() {
    if curl -sf "http://127.0.0.1:$VISION_PORT/health" >/dev/null 2>&1; then
        echo "vision: already up on $VISION_PORT"; return
    fi
    local path; path=$(resolve "$VISION_MODEL") || return 1
    echo "vision: starting $VISION_MODEL on GPU(s) $VISION_GPUS, port $VISION_PORT"
    CUDA_VISIBLE_DEVICES="$VISION_GPUS" setsid nohup "$PY" -m vllm.entrypoints.openai.api_server \
        --model "$path" \
        --served-model-name "$VISION_MODEL" \
        --port "$VISION_PORT" \
        --host 127.0.0.1 \
        --tensor-parallel-size "$(n_gpus "$VISION_GPUS")" \
        --max-model-len "$VISION_LEN" \
        --gpu-memory-utilization 0.90 \
        --limit-mm-per-prompt '{"image": 2, "video": 0}' \
        --mm-processor-kwargs "{\"max_pixels\": $VISION_MAX_PIXELS}" \
        > "$LOGDIR/vision.log" 2>&1 < /dev/null &
    echo "$!" > "$LOGDIR/vision.pid"
}

wait_up() {  # name port timeout_s logfile
    local name=$1 port=$2 timeout=$3 log=$4 i=0
    printf "  waiting for %s" "$name"
    while (( i < timeout )); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo " ready (${i}s)"; return 0
        fi
        # Fail fast instead of burning the whole timeout on a dead server.
        if grep -qE "Error|Traceback|CUDA out of memory" "$log" 2>/dev/null \
           && ! pgrep -f "api_server.*--port $port" >/dev/null; then
            echo " DIED - see $log"; tail -25 "$log"; return 1
        fi
        sleep 5; i=$((i + 5)); printf "."
    done
    echo " TIMEOUT after ${timeout}s - see $log"; tail -25 "$log"; return 1
}

case "${1:-start}" in
start)
    what="${2:-both}"
    [[ "$what" == both || "$what" == text   ]] && start_text
    [[ "$what" == both || "$what" == vision ]] && start_vision
    rc=0
    [[ "$what" == both || "$what" == text   ]] && { wait_up text   "$TEXT_PORT"   900 "$LOGDIR/text.log"   || rc=1; }
    [[ "$what" == both || "$what" == vision ]] && { wait_up vision "$VISION_PORT" 900 "$LOGDIR/vision.log" || rc=1; }
    exit $rc
    ;;
status)
    for pair in "text:$TEXT_PORT" "vision:$VISION_PORT"; do
        name=${pair%%:*}; port=${pair##*:}
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            model=$(curl -sf "http://127.0.0.1:$port/v1/models" \
                    | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
            echo "$name: UP   port $port  model=$model"
        else
            echo "$name: DOWN port $port"
        fi
    done
    ;;
stop)
    pkill -f "vllm.entrypoints.openai.api_server.*--port $TEXT_PORT"   && echo "text: stopped"
    pkill -f "vllm.entrypoints.openai.api_server.*--port $VISION_PORT" && echo "vision: stopped"
    exit 0
    ;;
logs)
    tail -f "$LOGDIR/${2:-text}.log"
    ;;
*)
    echo "usage: $0 {start [text|vision|both]|status|stop|logs [text|vision]}" >&2
    exit 2
    ;;
esac
