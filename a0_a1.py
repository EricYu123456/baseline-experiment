"""Replay identical native routes through two placements. All internal times are microseconds."""
from dataclasses import dataclass
import csv
from math import ceil
from statistics import mean

from aif_timing import (AIF, AIF_MINUS, AIF_MINUS_ECC, CHANNELS, CHANNEL_GBS, HANDOFF_US,
                        PAGE, PCIE_GBS, Flash, ceil_div, command_us, grouped_attention_us)
from routing import DRAM, HERE, MIB, layer_rows, models, place, q8, requests

COMMAND_US = 15.0
GROUPS = (1, 2, 4)


@dataclass(frozen=True)
class Scenario:
    name: str
    ddr_gbs: float = 86.4
    handoff_us: float = HANDOFF_US
    flash: Flash = AIF_MINUS
    parallel: bool = True
    extra_activation_us: float = 0.0

    def host(self, size):
        return size / (1000 * self.ddr_gbs)

    def command(self, cols, rows):
        # Mean TLC latency. The separate paper comparison uses its original TLC phase sequence.
        return command_us(cols, rows, self.flash, COMMAND_US, tlc=(40.0,))

    def load(self, size):
        """One bulk weight read. Stream NAND, ONFI, PCIe and DDR in a pipeline."""
        if not size:
            return 0.0
        pages = ceil_div(size, PAGE)
        flash = AIF_MINUS_ECC if self.flash == AIF_MINUS_ECC else AIF_MINUS
        return COMMAND_US + max(flash.read_us(pages), pages * PAGE / (CHANNELS * CHANNEL_GBS * 1000),
                                size / (PCIE_GBS * 1000), self.host(size))


MAIN = Scenario("AiF--")
SCENARIOS = (MAIN, Scenario("DDR75.6", ddr_gbs=75.6),
             Scenario("handoff0", handoff_us=0), Scenario("DDR75.6_handoff0", 75.6, 0),
             Scenario("ECC", flash=AIF_MINUS_ECC), Scenario("serial_FFN", parallel=False),
             Scenario("activation+5us", extra_activation_us=5), Scenario("full_AiF", flash=AIF))


def qkv_rows(m, groups):
    if groups not in GROUPS:
        raise ValueError("unsupported head grouping")
    if m.mla_rank:  # shared latent KV once, then only the remaining queries
        return [m.q_rows // groups + (m.kv_rows if i == 0 else 0) for i in range(groups)]
    return [(m.q_rows + m.kv_rows) // groups] * groups


def attention(m, s, length, arm, groups=1):
    """Whole-model QKV + attention, and W_O separately, at each actual KV length."""
    l, h = m.layers, m.hidden
    # A single current KV write and one scan. Under MLA, reuse the latent across groups.
    kv = 2 * m.kv_rows
    wo = q8(h * m.wo_cols)
    qkv = q8(h * (m.q_rows + m.kv_rows))
    commands = [s.command(h, rows) for rows in qkv_rows(m, groups)] if arm == "A0" else []
    projections = []
    for pos in length:
        host_attention = s.host(kv * (pos + 1) + m.mla_b)
        if arm == "A0":
            t = grouped_attention_us(commands, host_attention, s.handoff_us)
        else:
            t = s.host(qkv) + host_attention
        projections.append(l * t)
    return projections, l * (s.command(m.wo_cols, h) if arm == "A0" else s.host(wo))


def host_ffn(m, s, width):
    if not width:
        return 0.0
    # Read full weights, input/output, and the two inputs and one output of SwiGLU.
    return s.host(m.ffn(width) + 4 * (2 * m.hidden + 3 * width))


@dataclass(frozen=True)
class LayerTime:
    hot_shared: float
    cold_commands: float
    activation: float
    overlap: float

    @property
    def wall(self):
        return self.hot_shared + self.cold_commands + self.activation - self.overlap


def moe_layer(m, s, hot):
    """One routed layer, after routing and before reduction. Commands share one flash device."""
    h, w = m.hidden, m.expert_width
    cold = m.top_k - hot
    host = hot * host_ffn(m, s, w) + host_ffn(m, s, m.shared_width)
    # Each Gate+Up -> host SwiGLU -> Down chain completes before the next cold expert.
    device = cold * (s.command(h, 2 * w) + s.command(w, h))
    activation = cold * (s.host(3 * w * 4) + s.extra_activation_us)
    # Host activation preempts resident work. It can never overlap its own Down or use DDR twice.
    return LayerTime(host, device, activation, min(host, device) if s.parallel else 0.0)


def fixed(m, s):
    """Serialized host traffic per step, exclusive of both sides of the routed FFN."""
    h, k = m.hidden, m.top_k
    # Router weights, input, logits written/read for top-k, selected (ID, score) written/read.
    router = m.router + 4 * (h + 2 * m.experts + 4 * k)
    merge = 4 * h * (k + int(bool(m.shared_width)) + 1)
    # One embedding row, vocabulary projection and logits, norm weights, two residual adds/layer.
    other = q8(h) + q8(h * m.vocab) + 4 * m.vocab + m.norms + 2 * m.layers * 3 * h * 4
    return dict(router_merge=m.routed * s.host(router + merge),
                dense=m.dense_layers * host_ffn(m, s, m.dense_width), other=s.host(other))


def startup(m, s, request, placement):
    """Cold request, host prefill, then one top-up for each unseen resident (layer, ID)."""
    used = sum(map(len, request.seen))
    keep = sum(sum(i < placement.hot for i in ids) for ids in request.seen)
    missing = placement.hot * m.routed - keep
    # Common weights are one bulk stream. Load each layer's projections and each distinct
    # routed expert once. The CPU time is an independent warm last-logit-only observation.
    io = s.load(m.common) + m.layers * s.load(m.projections // m.layers) + used * s.load(m.expert)
    return dict(prefill_unique=used, retained=keep, missing=missing, topup_mib=missing * m.expert / MIB,
                topup_ms=missing * s.load(m.expert) / 1e3, prefill_cpu_s=request.cpu_us / 1e6,
                prefill_io_s=io / 1e6, ttft_s=(request.cpu_us + io) / 1e6)


def replay(m, s, req, p, hits, groups, attn, wo):
    times = [moe_layer(m, s, n) for n in range(m.top_k + 1)]
    parts = fixed(m, s)
    base = sum(parts.values()) + wo
    # hits[t][l] comes from that exact token and layer. Never take max over the whole token.
    moe = [sum(times[n].wall for n in step) for step in hits]
    total = [base + a + b for a, b in zip(attn, moe)]
    histogram = [0] * len(times)
    for step in hits:
        for n in step:
            histogram[n] += 1
    steps = len(hits)
    calls = sum(n * count for n, count in enumerate(histogram))
    parts.update(qkv_attention=mean(attn), wo=wo, moe=mean(moe))
    diag = {f"{key}_ms": sum(n * getattr(t, key) for t, n in zip(times, histogram)) / steps / 1e3
            for key in ("hot_shared", "cold_commands", "activation", "overlap")}
    start = startup(m, s, req, p)
    return dict(model=m.name, scenario=s.name, prompt=req.name, arm=p.arm, groups=groups,
                hot_per_layer=p.hot, hit_pct=100 * calls / (steps * m.top_k * m.routed),
                tpot_ms=mean(total) / 1e3, p95_ms=sorted(total)[ceil(.95 * steps) - 1] / 1e3,
                **{k + "_ms": v / 1e3 for k, v in parts.items()}, **diag, **start,
                decode_s=sum(total) / 1e6,
                e2e_s=start["ttft_s"] + start["topup_ms"] / 1e3 + sum(total) / 1e6)


def summarize(m, s, rows, group_costs):
    a0, a1 = ([r for r in rows if r["arm"] == arm] for arm in ("A0", "A1"))
    t0, t1 = (mean(r["tpot_ms"] for r in arm) for arm in (a0, a1))
    e0, e1 = (mean(r["e2e_s"] for r in arm) for arm in (a0, a1))
    best = a0[0]["groups"]
    summary = dict(model=m.name, scenario=s.name, ddr_gbs=s.ddr_gbs, handoff_us=s.handoff_us,
                   A0_ms=t0, A1_ms=t1, speedup=t0 / t1, A0_head_groups=best,
                   A0_e2e_s=e0, A1_e2e_s=e1, e2e_speedup=e0 / e1)
    for g, cost in group_costs.items():
        summary[f"A0_{g}_groups_ms"] = t0 + (cost - group_costs[best]) / 1e3
    for records in (a0, a1):
        arm = records[0]["arm"]
        for field in ("hot_per_layer", "hit_pct", "qkv_attention_ms", "wo_ms", "moe_ms",
                      "router_merge_ms", "dense_ms", "other_ms", "overlap_ms", "topup_ms", "ttft_s", "decode_s"):
            summary[f"{arm}_{field}"] = mean(r[field] for r in records)
    return summary


def reports(detail_scenarios=(MAIN,)):
    """Select which scenarios retain per-request diagnostics in addition to the summary."""
    out = {"a0_a1": [], "requests": [], "memory": [], "layers": []}
    for m in models():
        reqs = list(requests(m))
        # All prompts use the same input and output limits. No routing data enters the budget.
        lengths = {(r.input, r.output) for r in reqs}
        if len(lengths) != 1:
            raise ValueError("report each length combination separately")
        n_in, n_out = lengths.pop()
        positions = range(n_in + 1, n_in + n_out)
        placements = [place(m, arm, n_in, n_out) for arm in ("A0", "A1")]
        counts = {}
        for p in placements:
            out["memory"].append(dict(
                model=m.name, arm=p.arm, dram_mib=DRAM / MIB, common_mib=m.common / MIB,
                workspace_mib=m.workspace_mib, kv_mib=p.kv / MIB, projections_mib=p.projections / MIB,
                expert_mib=m.expert / MIB, routed_layers=m.routed, hot_per_layer=p.hot,
                hot_total=p.hot * m.routed, hot_mib=p.hot * m.routed * m.expert / MIB,
                spare_kv_mib=p.spare_kv / MIB))
            for r in reqs:
                hits = r.hits(p.hot)
                counts[r.name, p.arm] = hits
                out["layers"].extend(layer_rows(m, r, p, hits))

        for s in SCENARIOS:
            # Select a single fixed grouping by the projection model, before inspecting hits.
            options = {g: attention(m, s, positions, "A0", g) for g in GROUPS}
            costs = {g: mean(a) + wo for g, (a, wo) in options.items()}
            best = min(costs, key=costs.get)
            a1 = attention(m, s, positions, "A1")
            rows = []
            for r in reqs:
                for p in placements:
                    groups, times = (best, options[best]) if p.arm == "A0" else (0, a1)
                    rows.append(replay(m, s, r, p, counts[r.name, p.arm], groups, *times))
            out["a0_a1"].append(summarize(m, s, rows, costs))
            if s in detail_scenarios:
                out["requests"].extend(rows)
    return out


def write_reports(results, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    results = reports()
    write_reports(results, HERE / "results")
    for r in results["a0_a1"]:
        print(f"{r['model']:17s} {r['scenario']:18s} A0 {r['A0_ms']:7.2f} ms ({r['A0_head_groups']} group)  "
              f"A1 {r['A1_ms']:7.2f} ms  speedup {r['speedup']:.3f}x  E2E {r['e2e_speedup']:.3f}x")
