"""Build a private read-only guest input disk. Never publish weights, activations or KV."""
from pathlib import Path
import hashlib
import json
import shutil
import struct
import sys
from gguf import GGUFReader

REPO = Path(__file__).resolve().parents[2]


def pack(work, key):
    spec = json.loads((REPO / "data/qwen3_deepseek.json").read_text())[key]
    meta = json.loads((REPO / "data/routes/manifest.json").read_text())["models"][key]
    src = work / "samples"
    model = work / "models" / (key + ".gguf")
    if model.stat().st_size != spec["gguf_bytes"]:
        raise ValueError("wrong model size")
    tensors = {t.name: t for t in GGUFReader(str(model)).tensors}
    ds = key == "deepseek"
    with (work / f"{key}.img").open("wb") as out:
        out.write(struct.pack("<IIII", 0x31564d41, int(ds), spec["layers"], spec["top_k"]))
        for name, item in meta["requests"].items():
            stem = src / f"{key}_{name}"
            if hashlib.sha256(stem.with_suffix(".bin").read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"mismatched routing for {name}")
            with stem.with_suffix(".raw").open("rb") as f:
                shutil.copyfileobj(f, out)
        for layer in range(spec["layers"]):
            def write(name, count=None):
                t = tensors[f"blk.{layer}.{name}.weight"]
                n = t.n_bytes if count is None else t.n_bytes // spec["experts"] * count
                out.write(memoryview(t.data).cast("B")[:n])
            for field in (["q", "kv_a_mqa", "kv_a_norm", "k_b", "v_b"] if ds
                          else ["q", "k", "v", "q_norm", "k_norm"]):
                write("attn_" + field)
            write("attn_output")
            if layer >= spec["dense_layers"]:
                for field in ("gate", "up", "down"):
                    write(f"ffn_{field}_exps", spec["top_k"])
                if ds:
                    for field in ("gate", "up", "down"):
                        write(f"ffn_{field}_shexp")
        out.write(b"END1")
        out.write(bytes(-out.tell() % 512))


if __name__ == "__main__":
    pack(Path(sys.argv[1]), sys.argv[2])
