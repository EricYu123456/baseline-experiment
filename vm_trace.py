"""Read paired native and KVM traces. Store all replay intervals in microseconds."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from math import ceil, isfinite
from statistics import mean, median
from typing import NamedTuple

from host_attention import GROUPS
from routing import DATA, q8

BOOTS = (1, 2, 3)
BUCKETS = (1280, 1536, 1792, 2048)
CPU_FIELDS = ("qkv", "wo", "router", "merge", "dense", "shared", "other")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace(name, data):
    folder = data / "vm"
    meta = json.loads((folder / "manifest.json").read_text())
    check(all(meta[d] == digest(data / d / "manifest.json") for d in ("routes", "attention")),
          "unpaired VM inputs")
    path = folder / (name + ".csv.gz")
    check(meta["sha256"][path.name] == digest(path), f"bad timing checksum for {name}")
    return gzip.open(path, "rt", newline="")


def cpu_trace(m, reqs, profiles, data=DATA):
    out = {r.name: [] for r in reqs}
    with trace("cpu", data) as f:
        for row in csv.DictReader(f):
            if row["model"] != m.key:
                continue
            name = row["prompt"]
            i = len(out[name])
            step = profiles[name][i]
            ns = {k: int(row[k]) for k in CPU_FIELDS}
            check(int(row["step"]) == i + 1 and min(ns.values()) >= 0 and
                  (step.qkv_ns, step.wo_ns) == (ns["qkv"], ns["wo"]), "unpaired CPU operators")
            out[name].append({k: v / 1000 for k, v in ns.items()})
    check(all(len(out[r.name]) == r.output-1 for r in reqs), "missing CPU step")
    return out


class Pipeline(NamedTuple):
    wall: float  # includes W_O
    qkv: float   # entire producer span, including launch, packing and inter-command gaps
    handoff: float
    attention: float
    wo: float
    qkv_handoff_overlap: float
    qkv_attention_overlap: float
    ioctl: float


def timeline(groups, total, timestamps):
    """Work can start only when both the command and the preceding host group have finished."""
    check(groups in GROUPS and len(timestamps) == 4*groups, "bad timestamp count")
    qkv = timestamps[-3]
    device = host = wait = attention = ow = oa = service = 0
    for i in range(0, len(timestamps), 4):
        submit, done, start, end = timestamps[i:i+4]
        ready = max(host, done)
        check(device <= submit < done and ready <= start < end < total, "non-causal attention")
        wait += start - ready
        attention += end - start
        service += done - submit
        ow += max(0, min(qkv, start) - ready)
        oa += max(0, min(qkv, end) - start)
        device, host = done, end
    check(qkv + wait + attention - ow - oa == host, "pipeline does not close")
    return Pipeline(*(v/1000 for v in (total, qkv, wait, attention, total-host, ow, oa, service)))


class FFN(NamedTuple):
    wall: float
    hot_shared: float
    cold_commands: float
    activation: float
    overlap: float
    chain: float

    @property
    def host_ffn(self):
        # Union of host work, including exposed activation, dispatch and join overhead.
        return self.wall - self.cold_commands + self.overlap


def midpoint(rows):
    """Select by total elapsed time. Keep the two central trials' components together."""
    ordered = sorted(rows, key=lambda x: x.wall)
    i = len(ordered) // 2
    return type(ordered[0])(*(mean(pair) for pair in zip(ordered[i-1], ordered[i])))


def latency_summary(values):
    vals = sorted(values)
    return dict(samples=len(vals), p10_us=vals[ceil(.1*len(vals))-1], median_us=median(vals),
                p90_us=vals[ceil(.9*len(vals))-1])


@dataclass
class Table:
    pipes: dict
    ffn: dict


class Guest:
    def __init__(self, m, scene, qkv_rows, data=DATA):
        self.m = m
        self.info = dict(model=m.name, scenario=scene.name)
        full = scene.name == "full_AiF"
        roles = {f"qkv{g}_{i}": (m.hidden, n) for g in GROUPS
                 for i, n in enumerate(qkv_rows(m, g))}
        roles.update(wo=(m.wo_cols, m.hidden), gate_up=(m.hidden, 2*m.expert_width),
                     down=(m.expert_width, m.hidden))
        self.gemv, self.attn, self.experts = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        self.runs = []
        checked, finished, errors = set(), set(), defaultdict(list)
        with trace(m.key + ("_full" if full else "_minus"), data) as f:
            for boot, kind, *fields in csv.reader(f):
                b = int(boot)
                check(b in BOOTS and b not in finished, "bad boot ID")
                if kind == "verify":
                    check(b not in checked and int(fields[0]) == 4*m.layers and
                          0 <= float(fields[1]) <= 1e-5, "unverified attention operands")
                    checked.add(b)
                    continue
                check(b in checked, "missing reference")
                if kind == "stats":
                    cr, count, hits, misses, faults = map(int, fields)
                    # POST warmup, calibration, attention and FFN (warmup + six permutations).
                    expected = (3*(8+2*m.top_k) + 600 + 7*4*m.layers*sum(g+1 for g in GROUPS)
                                + 13*m.routed*m.top_k*(m.top_k+1))
                    check(cr == (9700 if full else 0) and count == hits == expected and
                          misses == faults == 0, "device counters disagree")
                    self.runs.append(dict(**self.info, boot=b, gemv=count, layout_hits=hits,
                                          misses=misses, major_faults=faults, cr_ns=cr,
                                          max_abs_error_11_threads=max(errors[b])))
                    finished.add(b)
                    continue
                r = int(fields[0])
                if kind == "gemv":
                    role = fields[1]
                    cols, rows, elapsed, internal, chip, pages = map(int, fields[2:])
                    check(roles[role] == (cols, rows) and pages == ceil(q8(cols*rows)/16384)
                          and elapsed > 0 and internal >= chip > 0, "bad GEMV shape or service")
                    dst = self.gemv[role]
                    sample = (elapsed / 1000, internal / 1000, chip / 1000, pages)
                elif kind == "attn":
                    padded, layer, g, total = map(int, fields[1:5])
                    error = float(fields[5])
                    check(isfinite(error) and error >= 0, "invalid attention result")
                    errors[b].append(error)
                    dst = self.attn[padded, layer, g]
                    sample = timeline(g, total, list(map(int, fields[6:])))
                elif kind == "ffn":
                    layer, h, mode = map(int, fields[1:4])
                    dst = self.experts[layer, h, mode]
                    sample = FFN(*(int(v)/1000 for v in fields[4:]))
                    host, cold = mode != 1 and (h > 0 or bool(m.shared_width)), mode != 0 and h < m.top_k
                    check(min(sample) >= 0 and (sample.hot_shared > 0) == host and
                          (sample.activation > 0) == (sample.cold_commands > 0) == cold and
                          sample.overlap <= min(sample.hot_shared, sample.cold_commands) and
                          sample.wall >= sample.chain >= sample.cold_commands + sample.activation - 1e-8 and
                          sample.host_ffn >= sample.hot_shared - 1e-8, "bad concurrent FFN timing")
                else:
                    raise ValueError(f"unknown record {kind}")
                check((b, r) not in dst, "duplicate trial")
                dst[b, r] = sample
        check(checked == finished == set(BOOTS), "incomplete guest")
        self.roles = roles
        for bank, keys, reps in [
            (self.gemv, set(roles), 60),
            (self.attn, {(n, l, g) for n in BUCKETS for l in range(m.layers) for g in GROUPS}, 6),
            (self.experts, {(l, h, mode) for l in range(m.dense_layers, m.layers)
                            for h in range(m.top_k+1) for mode in range(3)}, 6)
        ]:
            indices = {(b, r) for b in BOOTS for r in range(reps)}
            check(set(bank) == keys and all(set(v) == indices for v in bank.values()), "missing measurements")

    def table(self, boots=BOOTS):
        def select(runs):
            return midpoint([runs[b, r] for b in boots for r in range(6)])
        m = self.m
        pipes = {}
        for n in BUCKETS:
            for g in GROUPS:
                layers = [select(self.attn[n, l, g]) for l in range(m.layers)]
                pipes[n, g] = Pipeline(*map(sum, zip(*layers)))
        return Table(pipes, {k: select(v) for k, v in self.experts.items()})

    def diagnostics(self, out, table):
        out["vm_runs"].extend(self.runs)
        for role, (cols, rows) in self.roles.items():
            times, internal, chip, pages = zip(*self.gemv[role].values())
            out["vm_gemv"].append(dict(**self.info, role=role, cols=cols, rows=rows, pages=pages[0],
                **latency_summary(times), internal_us=median(internal), chip_us=median(chip),
                ioctl_minus_internal_us=median(t-d for t, d in zip(times, internal))))
        for (n, g), p in table.pipes.items():
            out["vm_attention"].append(dict(**self.info, padded_kv=n, groups=g,
                **{k + "_ms": v/1000 for k, v in p._asdict().items()},
                handoff_per_group_us=p.handoff/(g*self.m.layers)))
        for h in range(self.m.top_k + 1):
            layers = range(self.m.dense_layers, self.m.layers)
            host, cold, both = (FFN(*map(mean, zip(*(table.ffn[l, h, mode] for l in layers))))
                                for mode in range(3))
            out["vm_ffn"].append(dict(**self.info, hot=h, cold=self.m.top_k-h,
                layers=self.m.routed, host_only_us=host.wall, cold_only_us=cold.wall,
                concurrent_us=both.wall, saved_us=host.wall+cold.wall-both.wall,
                host_ffn_us=both.host_ffn, hot_shared_us=both.hot_shared,
                commands_us=both.cold_commands, activation_us=both.activation,
                overlap_us=both.overlap, chain_us=both.chain))
