"""Load the paired CPU measurements for exactly the requests in data/routes."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from math import isfinite
from statistics import mean, median

from routing import DATA

GROUPS = (1, 2, 4)
HEADER = "model,prompt,step,layer,padded,core,mla_b,cache,rope,norm,layout,mask,qkv,wo".split(",")


def padded_kv(context):
    return (context + 255) // 256 * 256


def group_factors(path, reqs):
    """Median of six kernel runs per position, then mean within one prompt and padded KV size."""
    samples = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            p, step, g, rep = r["prompt"], int(r["step"]), int(r["groups"]), int(r["repeat"])
            key = p, step, g, rep
            ns, err = int(r["ns"]), float(r["max_error"])
            if key in samples or ns <= 0 or not isfinite(err) or not 0 <= err <= 1e-5:
                raise ValueError(f"invalid attention sample {key}")
            samples[key] = (int(r["padded"]), ns)
    buckets = defaultdict(list)
    for req in reqs:
        for step in range(32, req.output, 64):
            padded = padded_kv(req.input + step)
            for g in GROUPS:
                runs = [samples.pop((req.name, step, g, i), None) for i in range(6)]
                if any(r is None or r[0] != padded for r in runs):
                    raise ValueError(f"missing or mismatched kernel runs at {req.name}/{step}/{g}")
                buckets[req.name, padded, g].append(median(r[1] for r in runs))
    if samples:
        raise ValueError("unexpected attention samples")
    return {(p, n, g): mean(vals) / mean(buckets[p, n, 1]) for (p, n, g), vals in buckets.items()}


@dataclass(frozen=True)
class Step:
    context: int
    padded: int
    core_us: float
    qkv_ns: int
    wo_ns: int
    layers_us: dict  # group count -> time of all heads for each layer, without QKV or W_O


def measurements(m, reqs, data=DATA):
    """Match prompt, KV length and layer. Keep full-inference times, scaling only the fused core."""
    folder = data / "attention"
    meta = json.loads((folder / "manifest.json").read_text())
    if hashlib.sha256((data / "routes/manifest.json").read_bytes()).hexdigest() != meta["routes_manifest_sha256"]:
        raise ValueError("attention measurements and routes must come from the same requests")
    groups = folder / f"{m.key}_groups.csv"
    layers = folder / f"{m.key}_layers.csv.gz"
    for path in (groups, layers):
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"][path.name]:
            raise ValueError(f"attention checksum mismatch for {path.name}")
    factors = group_factors(groups, reqs)
    out = {}
    with gzip.open(layers, "rt", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("incorrect attention trace columns")
        for req in reqs:
            out[req.name] = steps = []
            for step in range(1, req.output):
                context = req.input + step
                n = padded_kv(context)
                scale = {g: factors[req.name, n, g] for g in GROUPS}
                times = {g: [] for g in GROUPS}
                core_ns = qkv_ns = wo_ns = 0
                for layer in range(m.layers):
                    row = next(reader, [])
                    if (len(row) != len(HEADER) or row[:2] != [m.key, req.name]
                            or tuple(map(int, row[2:5])) != (step, layer, n)):
                        raise ValueError(f"unexpected attention row at {m.key}/{req.name}/{step}/{layer}")
                    qkv_ns += int(row[-2])
                    wo_ns += int(row[-1])
                    core, *aux = map(int, row[5:-2])
                    if core <= 0 or min(aux) < 0:
                        raise ValueError("invalid operator duration")
                    core_ns += core
                    extra = sum(aux)
                    for g in GROUPS:
                        times[g].append((core * scale[g] + extra) / 1000)
                steps.append(Step(context, n, core_ns / 1000, qkv_ns, wo_ns, times))
        if next(reader, None) is not None:
            raise ValueError("extra attention rows")
    return out


def by_length(m, profiles):
    """Report the input to the scheduler, before QKV, handoff or overlap."""
    buckets = defaultdict(list)
    for steps in profiles.values():
        for step in steps:
            buckets[step.padded].append(step)
    for n, steps in sorted(buckets.items()):
        yield dict(model=m.name, kv_min=min(t.context for t in steps), kv_max=max(t.context for t in steps),
                   padded_kv=n, steps=len(steps), core_ms=mean(t.core_us for t in steps) / 1000,
                   **{f"host_g{g}_ms": mean(sum(t.layers_us[g]) for t in steps) / 1000 for g in GROUPS})
