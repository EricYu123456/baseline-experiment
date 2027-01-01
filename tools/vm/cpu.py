"""Extract the other host operators from the same unsplit graph as the CPU attention trace."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = "qkv wo router merge dense shared other".split()


def steps(path, ds):
    step = 0
    active = attn = False
    with path.open() as lines:
        for line in lines:
            _, op, name, src, dim1, _, _, duration = line.rstrip().split("\t")
            if name == "embd" and dim1 == "1":
                if active:
                    raise ValueError("incomplete graph")
                active = True
                step += 1
                row = dict.fromkeys(COLUMNS, 0)
                cnt = row.copy()
            if not active:
                continue
            if attn:
                if op == "MUL_MAT" and src.endswith(".attn_output.weight"):
                    label = "wo"
                    attn = False
                elif op == "MUL_MAT" and src.split(".")[2] in {"attn_q", "attn_k", "attn_v", "attn_kv_a_mqa"}:
                    label = "qkv"
                else:
                    continue  # covered by attention layers or the guest pipeline
            elif name.startswith("attn_norm-"):
                attn = True
                label = "other"
            elif op == "MUL_MAT_ID" or name.startswith("ffn_moe_swiglu-"):
                continue  # replaced by the paired FFN benchmark
            elif name.startswith(("ffn_moe_weighted-", "ffn_moe_out-")) or (
                    op == "ADD" and name.startswith(("node_", "ffn_out-"))):
                label = "merge"
            elif name.startswith(("ffn_moe_logits-", "ffn_moe_probs-", "ffn_moe_argsort-", "ffn_moe_weights")):
                label = "router"
            elif name.startswith(("ffn_gate-", "ffn_up-", "ffn_swiglu-", "ffn_shexp-")) or (
                    op == "MUL_MAT" and src == "blk.0.ffn_down.weight"):
                label = "dense" if name.endswith("-0") else "shared"
            elif (op == "GET_ROWS" and name.startswith("node_")) or name in ("embd", "result_norm", "result_output") or name.startswith(("ffn_inp-", "ffn_norm-", "l_out-")):
                label = "other"
            else:
                raise ValueError((step, op, name, src))
            row[label] += int(duration)
            cnt[label] += 1
            if name == "result_output":
                expected = [54, 27, 4*26, 7*26, 4, 4*26, 4*27+5] if ds else [144, 48, 7*48, 8*48, 0, 0, 4*48+5]
                if list(cnt.values()) != expected or attn:
                    raise ValueError((step, cnt))
                yield (step, *row.values())
                active = False
    if active or step != 1023:
        raise ValueError("wrong step count")


def extract(prof, dest):
    manifest = json.loads((ROOT / "data/routes/manifest.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(dest / "cpu.csv.gz"), "wb", mtime=0) as raw, io.TextIOWrapper(raw) as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["model", "prompt", "step", *COLUMNS])
        for key, model in manifest["models"].items():
            for prompt, item in model["requests"].items():
                stem = prof / (key + "_" + prompt)
                if hashlib.sha256(stem.with_suffix(".bin").read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("wrong routing trace")
                for values in steps(stem.with_suffix(".tsv"), key == "deepseek"):
                    w.writerow([key, prompt, *values])


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
