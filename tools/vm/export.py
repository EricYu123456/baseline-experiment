"""Publish only timing records, with stable gzip headers and hashes of the paired inputs."""
from pathlib import Path
import gzip
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(work, out, attention=DATA / 'attention'):
    hashes = {"cpu.csv.gz": digest(out / "cpu.csv.gz")}
    for model in ("deepseek", "qwen3"):
        for profile in ("minus", "full"):
            stem = f"{model}_{profile}.csv"
            path = out / (stem + ".gz")
            with gzip.GzipFile(str(path), "wb", mtime=0) as f:
                for boot in range(1, 4):
                    lines = (work / f"boot{boot}" / stem).read_bytes().splitlines()
                    if not lines[0].startswith(b"verify,") or not lines[-1].startswith(b"stats,"):
                        raise ValueError(f"incomplete output: {stem}")
                    for line in lines:
                        f.write(str(boot).encode() + b"," + line + b"\n")
            hashes[path.name] = digest(path)
    info = dict(routes=digest(DATA / "routes/manifest.json"), attention=digest(attention / "manifest.json"),
                nvmevirt_aif="c01dbef3893eefcbace4dbad03ceee32a37b6048",
                patches={p.name: digest(p) for p in sorted(HERE.glob("*.patch"))}, sha256=hashes)
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    export(*(Path(a) for a in sys.argv[1:]))
