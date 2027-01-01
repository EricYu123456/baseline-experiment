#!/usr/bin/env bash
# Profile the same routes as data/routes. Save all new measurements outside the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../..")
work=$(realpath "${1:?usage: bash tools/attention/run.sh WORK LLAMA_SOURCE LLAMA_BUILD}")
src=$(realpath "${2:?missing llama.cpp source}")
build=$(realpath "${3:?missing build directory}")
prof="$work/run/prof"
ulimit -c 0
umask 077
mkdir -p "$prof" "$work/logs" "$work/attention"
if [[ -e "$src/.git" ]]; then
    test "$(git -C "$src" rev-parse HEAD)" = 927dada6c9143ba4c940b72004d2698fa5e4e930
fi
python3 -B "$repo/tools/prompts.py" "$work/run"
python3 -B - "$repo/data/routes/manifest.json" > "$prof/expected.sha256" <<'PY'
import json, sys
for model, spec in json.load(open(sys.argv[1]))["models"].items():
    print(spec["gguf_sha256"], " models/" + model + ".gguf")
PY
(cd "$work" && sha256sum -c "$prof/expected.sha256")
collector="$repo/tools/collect_routes.cpp"
flags=(-std=c++17 -O3 -I "$src/include" -I "$src/ggml/include")
libs=(-L "$build/bin" -Wl,-rpath,"$build/bin" -lllama -lggml -lggml-base -lggml-cpu)
g++ "${flags[@]}" -I "$src/ggml/src" "$collector" "$here/observer.cpp" -Wl,--export-dynamic "${libs[@]}" -ldl -o "$prof/profile"

g++ "${flags[@]}" -DSAMPLE_ATTENTION "$collector" "${libs[@]}" -o "$prof/groups"

export OMP_NUM_THREADS=12 OMP_DYNAMIC=false
for key in deepseek qwen3; do
    cores=${DEEPSEEK_CORES:-32-43}
    if [[ $key == qwen3 ]]; then cores=${QWEN3_CORES:-0-11}; fi
    model="$work/models/$key.gguf"
    for prompt in inventory systems nature; do
        stem=${key}_$prompt
        ATTN_LOG="$prof/$stem.tsv" taskset -c "$cores" "$prof/profile" "$key" "$model" \
            "$work/run/$prompt.txt" "$prof/$stem.bin" 12 1024 > "$work/logs/attn_$stem.log" 2>&1
    done
    for prompt in inventory systems nature; do
        stem=${key}_$prompt
        taskset -c "$cores" "$prof/groups" "$key" "$model" "$work/run/$prompt.txt" \
            "$prof/$stem-groups.bin" 12 1024 > "$prof/$stem.groups" 2> "$work/logs/attn_groups_$stem.log"
    done
done
python3 -B "$here/extract.py" "$prof" "$repo" "$work/attention"
