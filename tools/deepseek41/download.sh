#!/usr/bin/env bash
# Fetches the pinned inputs for DeepSeek into --models/deepseek41-flash-1214/. A file that matches its pin
# (size and SHA-256) is skipped; a mismatch stops the script with an error and nothing is deleted.
set -euo pipefail

usage() {
    printf 'Usage: %s --models DIR\n' "$0" >&2
    exit 2
}

models=
while (( $# )); do
    case $1 in
        --models)
            (( $# >= 2 )) && [[ -n $2 ]] || usage
            models=$2
            shift 2
            ;;
        *) usage ;;
    esac
done
[[ -n $models ]] || usage

check_pin() {
    local file=$1 size=$2 hash=$3 actual_size actual_hash
    actual_size=$(stat -c %s -- "$file")
    actual_hash=$(sha256sum < "$file")
    actual_hash=${actual_hash%% *}
    if [[ $actual_size != "$size" || $actual_hash != "$hash" ]]; then
        printf 'mismatch: %s (expected %s bytes, SHA-256 %s; got %s bytes, SHA-256 %s)%s\n' \
            "$file" "$size" "$hash" "$actual_size" "$actual_hash" \
            "$([[ $file == *.part ]] && printf '; delete it to restart')" >&2
        return 1
    fi
}

fetch() {
    local file=$1 url=$2 size=$3 hash=$4
    if [[ -e $file ]]; then
        check_pin "$file" "$size" "$hash"
        printf 'skipped: %s\n' "$file"
        return
    fi
    mkdir -p -- "$(dirname -- "$file")"
    if ! curl --fail -L -C - --output "$file.part" "$url"; then
        printf 'download failed: %s\n' "$file" >&2
        return 1
    fi
    check_pin "$file.part" "$size" "$hash"
    mv -- "$file.part" "$file"
    printf 'downloaded: %s\n' "$file"
}

model_dir=$models/deepseek41-flash-1214
ista_url=https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/02631ea947c2548e52b520d72a8fe63d43804bf5
base_url=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522
shard=DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M
drafter=dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf
vision=mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf

fetch "$model_dir/$shard-00001-of-00005.gguf" \
    "$ista_url/$shard-00001-of-00005.gguf" 5779749 \
    d382675d3c36746e39bc332d8917df124b4f27c8383c4ae3700cf436d4dcbf60
fetch "$model_dir/$shard-00002-of-00005.gguf" \
    "$ista_url/$shard-00002-of-00005.gguf" 39906244064 \
    733b153bb47ba1e4e988f0ce4e293a2181c76379cdd8987342ef5aa204dc43e8
fetch "$model_dir/$shard-00003-of-00005.gguf" \
    "$ista_url/$shard-00003-of-00005.gguf" 39052700384 \
    d1847b0e7cffc0fca110de5107ecb17055c06dcce3140e84b30e28ad301291ca
fetch "$model_dir/$shard-00004-of-00005.gguf" \
    "$ista_url/$shard-00004-of-00005.gguf" 39715165312 \
    ce383262780b36df5e2ab1f0395b4c0eb0f95d37d1c722dfd5b543ab71f34665
fetch "$model_dir/$shard-00005-of-00005.gguf" \
    "$ista_url/$shard-00005-of-00005.gguf" 2359809152 \
    9d989b9513fee606692b72cbcd64ea443d99fec89cd634074c1beaa5f35fa105
fetch "$model_dir/$drafter" "$ista_url/$drafter" 8506280032 \
    f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd
fetch "$model_dir/$vision" "$ista_url/$vision" 972208096 \
    2ea2e7ba633ce29279d184392314874258cf34fb6d7f9be4572e2cc2e6f82cde

# The Engram tables as DeepSeek released them (FP8): the quantized copies have no quality measurement.
fetch "$model_dir/engram/model-00047-of-00048.safetensors" \
    "$base_url/model-00047-of-00048.safetensors" 101535150936 \
    d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf
fetch "$model_dir/engram/model-00048-of-00048.safetensors" \
    "$base_url/model-00048-of-00048.safetensors" 101537926640 \
    56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead
