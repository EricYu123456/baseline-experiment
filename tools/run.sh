#!/usr/bin/env bash
# Run from the repository root. The scratch directory contains two preconverted GGUFs.
set -euo pipefail
work=$(realpath "${1:?usage: bash tools/run.sh WORK LLAMA_SOURCE LLAMA_BUILD}")
src=$(realpath "${2:?missing llama.cpp source}")
build=$(realpath "${3:?missing build directory}")
rev=927dada6c9143ba4c940b72004d2698fa5e4e930
if [[ "$(git -C "$src" rev-parse HEAD)" != "$rev" ]]; then
    echo "Expected llama.cpp $rev" >&2
    exit 1
fi
mkdir -p "$work"/{run,logs}
g++ -O3 -std=c++17 -I"$src/include" -I"$src/ggml/include" tools/collect_routes.cpp \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lllama -lggml -lggml-base -o "$work/run/collector"
python3 -B tools/prompts.py "$work/run"
for key in qwen3 deepseek; do
    model="$work/models/$key.gguf"
    sha256sum "$model" > "$work/logs/$key.sha256"
    for prompt in inventory systems nature; do
        stem="${key}_$prompt"
        "$work/run/collector" "$key" "$model" "$work/run/$prompt.txt" "$work/run/$stem.bin" 12 1024 \
            > "$work/logs/$stem.log" 2>&1
        "$work/run/collector" "$key" "$model" "$work/run/$prompt.txt" "$work/run/$stem.us" 12 prefill \
            > "$work/logs/$stem.bench" 2>&1
    done
done
python3 -B tools/package.py "$work" "$work/routes"
