#!/usr/bin/env bash
# Recollect snapshots and run three independent boots of each profile.
set -euo pipefail
umask 077
ulimit -c 0
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../..")
work=$(realpath "${1:?usage: run.sh WORK KERNEL [GGUF_PYTHON]}")
kernel=$(realpath "${2:?provide a readable kernel matching uname -r}")
python=${3:-python3}
export SRC="$work/src" BUILD="$work/build"
cd "$work"
mkdir -p samples vm
python3 -B "$here/cpu.py" run/prof vm
python3 -B "$repo/tools/prompts.py" samples
g++ -O3 -std=c++17 -DSNAPSHOT_AIF -I"$SRC/include" -I"$SRC/ggml/include" \
    "$repo/tools/collect_routes.cpp" -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" -lllama -lggml -lggml-base -o snapshot
export OMP_NUM_THREADS=12 OMP_DYNAMIC=false
for key in deepseek qwen3; do
    cores=0-11
    if [[ $key == deepseek ]]; then cores=32-43; fi
    hash=$(python3 -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["gguf_sha256"])' \
        "$repo/data/routes/manifest.json" "$key")
    echo "$hash  models/$key.gguf" | sha256sum -c -
    idx=0
    for p in inventory systems nature; do
        stem=${key}_$p
        SNAPSHOT_FILE="samples/$stem.raw" SNAPSHOT_SHARD=$idx taskset -c "$cores" \
            ./snapshot "$key" "models/$key.gguf" "samples/$p.txt" "samples/$stem.bin" 12 1024 \
            > "samples/$stem.log" 2>&1
        cmp "samples/$stem.bin" <(gzip -dc "$repo/data/routes/$stem.bin.gz")
        idx=$((idx+1))
    done
    PYTHONPATH="$SRC/gguf-py" "$python" -B "$here/pack.py" "$work" "$key"
done

rev=c01dbef3893eefcbace4dbad03ceee32a37b6048
if [[ ! -d upstream/.git ]]; then git clone https://github.com/Chanyeong-Yoon/nvmevirt-aif.git upstream; fi
for profile in minus full; do
    mkdir "$profile"
    git -C upstream archive "$rev" | tar -x -C "$profile"
    patch=ordinary
    if [[ $profile == full ]]; then patch=full; fi
    (cd "$profile"; git apply --no-index "$here/$patch.patch"; make -j6)
done
pair() {
    bash "$here/build_guest.sh" "$1"
    for key in "$2" "$3"; do
        python3 -B "$here/launch.py" "$kernel" "$key" "$1"
        cp "${key}_$1.csv" "boot$boot/"
    done
}
for boot in 1 2 3; do
    mkdir "boot$boot"
    if [[ $boot == 2 ]]; then
        pair full qwen3 deepseek
        pair minus deepseek qwen3
    else
        pair minus qwen3 deepseek
        pair full deepseek qwen3
    fi
done
python3 -B "$here/export.py" "$work" vm "$work/attention"
