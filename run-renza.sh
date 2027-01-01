#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s PRESET\nPresets: qwen, qwen-loop, deepseek, nemochonk, nemochonk-abl\n' "$0" >&2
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
        export STRATA_ADAPT_FETCH=1 STRATA_SELECT_TWO_PASS=1 STRATA_ROUTE_TAIL_SKIP=0 STRATA_EXP_MODE=0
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
        model=$RENZA_MODELS/deepseek41-flash-1214
        export DS4_STREAM=1 DS4_COPY_PIN=1 DS4_DSPARK_VRAM=0 DS4_DSPARK_HOT_EXP=8
        args=(
            -c 1000000
            -m "$model/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf"
            --vision "$model/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
            --prefill-chunk 8192
            --kv-disk-dir "$RENZA_KV_DIR" --kv-disk-space-mb 4096
            --kv-cache-cold-max-tokens 0
            --
            --engram "$model/engram"
            --dspark-gguf "$model/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
            --reserve-mib 390 --cpu-threads 6
        )
        ;;
    nemochonk|nemochonk-abl)
        # Integer kernels. Writing: NCX_EXP_I8=1 (experts), NCX_IQ_FP32=0 (dense weights).
        # Reading a prompt: NCX_GROUPED_I8=1; set it to 0 to read in floating point again (about 25% slower).
        # NCX_OVERLAP=0: the mixer on a second stream is no faster on this card and costs 85 hot experts.
        export NCX_EXP_I8=1 NCX_IQ_FP32=0 NCX_GROUPED_I8=1 NCX_OVERLAP=0
        args=(
            -c 1000000
            -m "$RENZA_MODELS/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf"
            --kv-disk-dir "$RENZA_KV_DIR" --kv-disk-space-mb 16384 --kv-ram-sessions 3 --parallel-turn-tokens 512
            --
            --kv bf16 --cpu-experts 6
        )
        if [[ $1 == nemochonk-abl ]]; then
            args+=(--mask "$RENZA_MODELS/nemochonk-nano/mistral-5-nano-uncensored.gguf")
        fi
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
