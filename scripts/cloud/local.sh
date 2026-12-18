#!/usr/bin/env bash
# Linux x86_64, no accounts. Downloads are verified before extraction or use.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
test "$(uname -sm)" = "Linux x86_64"
if [[ ! -x desk/.venv/bin/python ]]; then bash scripts/cloud/setup.sh; fi
(
    cd desk/.tools
    fetch() {
        if ! echo "$2  $1" | sha256sum -c --status; then
            curl -fsSL --retry 3 "$3" -o "$1.part"
            echo "$2  $1.part" | sha256sum -c -
            mv "$1.part" "$1"
        fi
    }
    fetch llama.tar.gz 9e3aa2bfe94f6c991dda3ad4b1f5b4b73cec563123eb9b0a67d2bd0e5012d096 \
        https://github.com/ggml-org/llama.cpp/releases/download/b13465/llama-b13465-bin-ubuntu-x64.tar.gz
    fetch qwen.gguf 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e \
        'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf?download=true'
    mkdir -p llama
    tar -xzf llama.tar.gz --strip-components=1 -C llama
)
exec desk/.venv/bin/python scripts/cloud/research.py "$@"
