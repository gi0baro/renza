#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s PRESET\nPresets: qwen, qwen-loop, deepseek\n' "$0" >&2
    exit 2
}

(( $# == 1 )) || usage
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RENZA_MODELS=${RENZA_MODELS:-/data/ML/models-renza}
RENZA_DATA=${RENZA_DATA:-$repo/data}
RENZA_KV_DIR=${RENZA_KV_DIR:-$HOME/.cache/renza/kv}

case $1 in
    qwen|qwen-loop)
        native=$RENZA_MODELS/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
        export STRATA_ADAPT_FETCH=1 STRATA_SELECT_TWO_PASS=1 STRATA_IQ4_W4A8=1 STRATA_ROUTE_TAIL_SKIP=0
        args=(
            -c 278528
            -m "$native"
            --pack "$RENZA_DATA/qwen/pack"
            --mtp-model "$RENZA_DATA/qwen/mtp/rt"
            --vision "$RENZA_MODELS/mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf"
            --kv-disk-dir "$RENZA_KV_DIR" --kv-disk-space-mb 8192 --kv-ram-sessions 3 --parallel-turn-tokens 512
            --
            --ple-gguf "$native"
            --expert-profile "$RENZA_DATA/qwen/expert-profile.bin"
            --expert-cache auto --prefill auto --spec 4 --kv int8
            --kv-resident 32768 --vram-reserve-mib 420 --spec-min-p 0.8
            --adapt-every 2 --adapt-swaps 96 --adapt-decay 0.837 --pool-workers 6
        )
        if [[ $1 == qwen-loop ]]; then
            args+=(--loop-adapter "$RENZA_DATA/qwen/loop/ckpt_merged_v31.safetensors" --loop-passes 2)
        fi
        ;;
    deepseek)
        native=$RENZA_MODELS/deepseek41-flash-1017/DeepSeek-V4.1-Flash-1017-CoderPlus240-IQ2_XXS-00001-of-00004.gguf
        export MAYA_DS4_DRAFT_VRAM=16 DS4_FLOW_COPY_DMA=1
        args=(
            -c 1000000
            -m "$native"
            --pack "$RENZA_DATA/deepseek41-flash-1017/pack"
            --prefill-chunk 8192
            --kv-disk-dir "$RENZA_KV_DIR" --kv-disk-space-mb 4096
            --kv-cache-cold-max-tokens 0
            --
            --expert-profile "$RENZA_MODELS/deepseek41-flash-1017/magma/expert-profile-240.bin"
            --reserve-mib 390 --cpu-threads 6
        )
        ;;
    *) usage ;;
esac

: "${RENZA_API_KEY:?RENZA_API_KEY must be set}"
binary=$repo/build/renza
if [[ ! -x $binary ]]; then
    printf 'Missing executable: %s\nBuild it with: cmake --build "%s/build" --target renza\n' \
        "$binary" "$repo" >&2
    exit 1
fi

exec "$binary" --host 0.0.0.0 --port "${RENZA_PORT:-8844}" --api-key "$RENZA_API_KEY" "${args[@]}"
