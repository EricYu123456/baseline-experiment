"""Account for the GGUF tensors, reserve DRAM, and replay native per-token top-k IDs."""
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MIB = 1024**2
DRAM = 8192 * MIB


def q8(elements):
    """32 signed bytes and one FP16 scale per block."""
    if elements % 32:
        raise ValueError("partial Q8_0 block")
    return elements // 32 * 34


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    source: str
    layers: int
    dense_layers: int
    experts: int
    top_k: int
    hidden: int
    expert_width: int
    shared_width: int
    dense_width: int
    q_rows: int
    kv_rows: int
    wo_cols: int
    mla_rank: int
    extra_norm_elements: int
    vocab: int
    gguf_bytes: int
    header_bytes: int
    workspace_mib: int

    @property
    def routed(self):
        return self.layers - self.dense_layers

    @property
    def kv_per_token(self):
        return self.layers * self.kv_rows * 2  # F16, shared latent + RoPE key under MLA

    def ffn(self, width):
        return q8(3 * self.hidden * width)

    @property
    def expert(self):
        return self.ffn(self.expert_width)

    @property
    def projections(self):
        return self.layers * q8(self.hidden * (self.q_rows + self.kv_rows + self.wo_cols))

    @property
    def mla_b(self):
        # K_B and V_B are applied inside compressed attention on the host in both arms.
        return q8(2 * self.mla_rank * self.wo_cols)

    @property
    def router(self):
        return 4 * self.hidden * self.experts  # native F32 router

    @property
    def norms(self):
        return 4 * (self.hidden + self.layers * (2 * self.hidden + self.extra_norm_elements))

    @property
    def common(self):
        return (self.header_bytes + 2 * q8(self.vocab * self.hidden) + self.norms
                + self.layers * self.mla_b + self.dense_layers * self.ffn(self.dense_width)
                + self.routed * (self.router + self.ffn(self.shared_width)))

    def __post_init__(self):
        total = self.common + self.projections + self.routed * self.experts * self.expert
        if total != self.gguf_bytes:
            raise ValueError(f"{self.key}: tensor inventory {total} != GGUF bytes {self.gguf_bytes}")


def models():
    specs = json.loads((DATA / "qwen3_deepseek.json").read_text())
    return [Model(key, **spec) for key, spec in specs.items()]


@dataclass(frozen=True)
class Placement:
    arm: str
    hot: int
    kv: int
    projections: int
    spare_kv: int


def place(m, arm, max_input, max_output, dram=DRAM):
    if arm not in ("A0", "A1") or min(max_input, max_output) < 1:
        raise ValueError("invalid arm or request limit")
    kv = (max_input + max_output) * m.kv_per_token
    projections = m.projections if arm == "A1" else 0
    room = dram - m.common - m.workspace_mib * MIB - kv - projections
    if room < 0:
        raise ValueError("insufficient DRAM for fixed allocations and KV")
    per_id = m.routed * m.expert
    hot = min(m.experts, room // per_id)
    return Placement(arm, hot, kv, projections, room - hot * per_id)


@dataclass
class Request:
    name: str
    input: int
    output: int
    cpu_us: float
    seen: list     # set of IDs per layer, prefill only
    decode: list   # ordered positions, each a list of top-k byte strings

    def hits(self, hot):
        return [[sum(i < hot for i in ids) for ids in step] for step in self.decode]


def parse_routes(m, raw, n_input, n_output):
    stride = m.top_k * m.routed
    if min(n_input, n_output) < 1 or len(raw) != (n_input + n_output - 1) * stride:
        raise ValueError("incorrect route length")
    seen = [set() for _ in range(m.routed)]
    decode = []
    for offset in range(0, len(raw), stride):
        step = []
        for layer in range(m.routed):
            start = offset + layer * m.top_k
            ids = raw[start:start + m.top_k]
            if max(ids) >= m.experts or len(set(ids)) != m.top_k:
                raise ValueError(f"invalid top-k at position {offset // stride}, layer {layer + m.dense_layers}")
            if offset < n_input * stride:
                seen[layer].update(ids)
            else:
                step.append(ids)
        if step:
            decode.append(step)
    return seen, decode


def requests(m):
    folder = DATA / "routes"
    meta = json.loads((folder / "manifest.json").read_text())
    for name, run in meta["models"][m.key]["requests"].items():
        raw = gzip.decompress((folder / f"{m.key}_{name}.bin.gz").read_bytes())
        if hashlib.sha256(raw).hexdigest() != run["sha256"]:
            raise ValueError("route checksum mismatch")
        seen, decode = parse_routes(m, raw, meta["input"], meta["output"])
        yield Request(name, meta["input"], meta["output"], median(run["warm_prefill_us"]), seen, decode)


def layer_rows(m, request, placement, hits):
    target = set(range(placement.hot))
    for layer, seen in enumerate(request.seen):
        calls = sum(step[layer] for step in hits)
        total = m.top_k * len(hits)
        yield dict(model=m.name, prompt=request.name, arm=placement.arm,
                   layer=layer + m.dense_layers, hot_per_layer=placement.hot,
                   prefill_unique=len(seen), retained=len(seen & target),
                   missing=len(target - seen), missing_ids=" ".join(map(str, sorted(target - seen))),
                   hot_calls=calls, cold_calls=total - calls, hit_pct=100 * calls / total)
