#!/usr/bin/env bash
# Fetches the pinned inputs for DeepSeek into --models/deepseek41-flash-1017/. A file that matches its pin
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

model_dir=$models/deepseek41-flash-1017
coder_url=https://huggingface.co/darrellbest/DeepSeek-V4.1-Flash-1017-CoderPlus240-GGUF/resolve/97bc52e213642198d370b4a70940fd35007560a4
engram_url=https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/65d53bc8be65123e255ff02f3ded958b6dbf54fd
base_url=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170
shard=DeepSeek-V4.1-Flash-1017-CoderPlus240-IQ2_XXS
engram=DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
profile=magma/expert-profile-240.bin

fetch "$model_dir/$shard-00001-of-00004.gguf" \
    "$coder_url/$shard-00001-of-00004.gguf" 24424486464 \
    db456d62bc0e4955e378b520f41168bc738ff37ff46a8cc95a696962f771eed8
fetch "$model_dir/$shard-00002-of-00004.gguf" \
    "$coder_url/$shard-00002-of-00004.gguf" 24617781984 \
    808faa3ae0f30618be73f9d57341a4d590154f01b6493a17d9d4dd501e9feb8f
fetch "$model_dir/$shard-00003-of-00004.gguf" \
    "$coder_url/$shard-00003-of-00004.gguf" 24529308256 \
    8bb0e5eb81d2c3e368d7d2bed3c99506e486a642b2baf57791a262893df23e6f
fetch "$model_dir/$shard-00004-of-00004.gguf" \
    "$coder_url/$shard-00004-of-00004.gguf" 15080789632 \
    4244c3d519b5bd3890690be13fce84833e38c0370002ce7c235d3cf999dd82f6
fetch "$model_dir/engram/$engram" "$engram_url/$engram" 110595290816 \
    3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3
fetch "$model_dir/$profile" "$coder_url/$profile" 41280 \
    74d696f77e2c452b7eef983001dc515bc7712d3302a4c6cafb161397af5928a4

fetch "$model_dir/dspark-src/model-00044-of-00048.safetensors" \
    "$base_url/model-00044-of-00048.safetensors" 2652728736 \
    3e8ac315c2bcca3e83c5e6e25c5758a75c03732063a6ff0c1b0e24b9ff49f6e6
fetch "$model_dir/dspark-src/model-00045-of-00048.safetensors" \
    "$base_url/model-00045-of-00048.safetensors" 2573998176 \
    9c73b27c4343236790008979d5e0b565f687aa64440031b9e096fed1ab8039c5
fetch "$model_dir/dspark-src/model-00046-of-00048.safetensors" \
    "$base_url/model-00046-of-00048.safetensors" 2706402896 \
    1dccc19a3741972c661de734572dc7d4b899e6e99bfbdf3ae4e057c707e5b339
fetch "$model_dir/vision-src/model-00001-of-00048.safetensors" \
    "$base_url/model-00001-of-00048.safetensors" 970533624 \
    13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec

config_size=3311
config_hash=8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
fetch "$model_dir/dspark-src/config.json" "$base_url/config.json" "$config_size" "$config_hash"
fetch "$model_dir/vision-src/config.json" "$base_url/config.json" "$config_size" "$config_hash"
