#!/usr/bin/env bash
# Run inside the private work directory with a matching kernel and module tree.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
mkdir -p root/{bin,lib,lib64,dev,tmp,sys,proc}
cp "$here/init" root/
cp /bin/busybox root/bin/
for mod in nvme-auth nvme-core nvme; do
    path=$(modinfo -n "$mod")
    case "$path" in
        *.zst) zstd -qd -c "$path" > "root/$mod.ko" ;;
        *.ko) cp "$path" root/ ;;
        *) echo "Unrecognized module: $path" >&2; exit 1 ;;
    esac
done
cp "$1/nvmev.ko" root/
g++ -std=c++17 -O3 -fopenmp -march=native -I"$SRC/ggml/include" -I"$1" "$here/bench.cpp" \
    -o root/bench -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" -lggml -lggml-cpu -lggml-base -pthread
ldd root/bench | awk '/=> \// {print $3}' | while read -r lib; do cp -L "$lib" root/lib/; done
cp -L /lib64/ld-linux-x86-64.so.2 root/lib64/
(cd root && find . -print0 | cpio --quiet --null -o -H newc) | gzip -1n > guest.cpio.gz
