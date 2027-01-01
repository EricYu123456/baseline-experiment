"""Pack only the six route tensors and public benchmark metadata, never weights or completions."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

from prompts import prompts

if __name__ == "__main__":
    work, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    meta = {"llama_cpp": "927dada6c9143ba4c940b72004d2698fa5e4e930",
            "input": 1024, "output": 1024, "threads": 12, "models": {}}
    specs = json.loads((Path(__file__).resolve().parents[1] / "data/qwen3_deepseek.json").read_text())
    for key in ("qwen3", "deepseek"):
        spec = specs[key]
        size = 2047 * (spec["layers"] - spec["dense_layers"]) * spec["top_k"]
        checksum = (work / "logs" / (key + ".sha256")).read_text().split()[0]
        if not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError("bad GGUF checksum")
        runs = {}
        for name, _, _ in prompts():
            stem = key + "_" + name
            data = (work / "run" / (stem + ".bin")).read_bytes()
            log = (work / "logs" / (stem + ".log")).read_text()
            match = re.search(r"positions=2047 suppressed_eog=(\d+)", log)
            timings = (work / "run" / (stem + ".us")).read_text().split()
            if not match or len(data) != size or len(timings) != 3 or min(map(int, timings)) <= 0:
                raise ValueError("incomplete collection: " + stem)
            runs[name] = dict(sha256=hashlib.sha256(data).hexdigest(),
                              suppressed_eog=int(match[1]), warm_prefill_us=list(map(int, timings)))
            (out / (stem + ".bin.gz")).write_bytes(gzip.compress(data, mtime=0))
        meta["models"][key] = dict(gguf_sha256=checksum, requests=runs)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
