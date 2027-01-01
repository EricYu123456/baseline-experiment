"""Read unsplit CPU node timing traces and keep just the measured decoder layers."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

HEADER = "model,prompt,step,layer,padded,core,mla_b,cache,rope,norm,layout,mask,qkv,wo".split(",")
# The last nine columns are nanoseconds. Input layer norm, residuals and MoE are out of scope.
def component(op, name, src):
    if op == "FLASH_ATTN_EXT":
        return "core"
    if op == "MUL_MAT":
        kind = src.split(".")[2]
        if kind in {"attn_q", "attn_k", "attn_v", "attn_kv_a_mqa"}:
            return "qkv"
        if kind in {"attn_k_b", "attn_v_b"}:
            return "mla_b"
        if kind == "attn_output":
            return "wo"
    if op == "SET_ROWS" and name.startswith("cache_"):
        return "cache"
    if op == "ROPE":
        return "rope"
    if op == "MUL" and src.startswith("norm-"):
        return "norm"
    if op in ("CONCAT", "CONT"):
        return "layout"
    if op == "CPY" and "mask" in name:
        return "mask"
    raise ValueError((op, name, src))


def parse(file, key, prompt, n_layers):
    count = 0
    active = None
    with file.open() as lines:
        for line in lines:
            graph, op, name, src, dim1, padded, dim2, ns = line.rstrip("\n").split("\t")
            if name.startswith("attn_norm-") and dim1 == "1":
                assert active is None
                active = graph
                layer = int(name.split("-")[-1])
                assert layer == count % n_layers
                buckets = {k: 0 for k in HEADER[5:]}
                counts = dict.fromkeys(buckets, 0)
                continue
            if active is None:
                continue
            assert graph == active
            category = component(op, name, src)
            buckets[category] += int(ns)
            counts[category] += 1
            if category == "core":
                assert dim2 == "1" and name == f"__fattn__-{layer}"
                kv = int(padded)
                assert dim1 == ("32" if key == "qwen3" else "16")
            if category == "wo":
                assert src == f"blk.{layer}.attn_output.weight"
                assert counts["core"] == counts["wo"] == 1
                assert counts["qkv"] == (3 if key == "qwen3" else 2)
                assert counts["cache"] == (2 if key == "qwen3" else 1)
                assert counts["mla_b"] == (0 if key == "qwen3" else 2)
                assert counts["rope"] == 2
                step = count // n_layers + 1
                assert 1024 + step <= kv <= 2048
                yield [key, prompt, step, layer, kv, *buckets.values()]
                count += 1
                active = None
    assert active is None and count == 1023*n_layers, (file, count)


def extract(raw, repo, key, dest):
    manifest = json.loads((repo / "data/routes/manifest.json").read_text())
    specs = json.loads((repo / "data/qwen3_deepseek.json").read_text())
    assert manifest["input"] == manifest["output"] == 1024
    target = dest / (key + "_layers.csv.gz")
    with gzip.GzipFile(filename=str(target), mode="wb", compresslevel=6, mtime=0) as compressed, \
            io.TextIOWrapper(compressed, newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for prompt, info in manifest["models"][key]["requests"].items():
            stem = f"{key}_{prompt}"
            digest = hashlib.sha256((raw / (stem + ".bin")).read_bytes()).hexdigest()
            assert digest == info["sha256"], (stem, digest)
            w.writerows(parse(raw / (stem + ".tsv"), key, prompt, specs[key]["layers"]))
            print(stem, "route SHA-256 and operator counts OK")
    samples = ["prompt,step,padded,groups,repeat,ns,max_error"]
    for prompt, info in manifest["models"][key]["requests"].items():
        stem = f"{key}_{prompt}"
        lines = (raw / f"{stem}.groups").read_text().splitlines()
        assert lines[-1].startswith("positions=2047") and len(lines) == 289
        assert hashlib.sha256((raw / f"{stem}-groups.bin").read_bytes()).hexdigest() == info["sha256"]
        samples.extend(prompt + "," + row for row in lines[:-1])
    (dest / (key + "_groups.csv")).write_text("\n".join(samples) + "\n")


if __name__ == "__main__":
    raw, repo, output = map(Path, sys.argv[1:4])
    output.mkdir(parents=True, exist_ok=True)
    if not __debug__:
        raise RuntimeError("Run without -O so all trace checks are active")
    hashes = {}
    for key in ("qwen3", "deepseek"):
        extract(raw, repo, key, output)
        for suffix in ("groups.csv", "layers.csv.gz"):
            name = f"{key}_{suffix}"
            hashes[name] = hashlib.sha256((output / name).read_bytes()).hexdigest()
    routes = (repo / "data/routes/manifest.json").read_bytes()
    meta = dict(routes_manifest_sha256=hashlib.sha256(routes).hexdigest(), sha256=hashes)
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
