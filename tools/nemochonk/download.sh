#!/usr/bin/env bash
# Fetches the pinned files for NemoChonk Nano into --models/nemochonk-nano/. A file that matches its pin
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

model_dir=$models/nemochonk-nano
repo_url=https://huggingface.co/antirez/mistral-5-nano-gguf/resolve/f945e289c70ea361978573377000f3b740b55923
# Mistral's routed experts as released (MXFP4), dense weights Q8_0; the MTP head and ds4's image encoder are
# inside the same file.
model=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf

fetch "$model_dir/$model" "$repo_url/$model" 58510837120 \
    e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b

mask_url=https://huggingface.co/Maximilian228/Mistral-5-Nano-Uncensored-Mask-Strata/resolve/0c1425cca19c0e93d92e23bac7737fe795365c53
mask=mistral-5-nano-uncensored.gguf

fetch "$model_dir/$mask" "$mask_url/$mask" 111232 \
    77d4f670eb538258c2d546bbaf5ea2306e353f3c8aca63a36771f52373ffd177
