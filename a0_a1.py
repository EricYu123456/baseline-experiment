"""A0 (QKV and W_O in flash) against A1 (QKV and W_O on the host) for Qwen3-30B and DeepSeek-V2-Lite."""
import csv
import json
from pathlib import Path

from aif_timing import AIF, AIF_MINUS, AIF_MINUS_ECC, grouped_attention_us

HERE = Path(__file__).parent
MODES = {"AiF": AIF, "AiF--": AIF_MINUS, "AiF-- + ECC": AIF_MINUS_ECC}


def experts_ms(m, arm, flash):
    """Cold experts run in flash. The host computes its slice at the same time and always finishes first."""
    f = m["flash"]
    one = f["expert_overhead_us"] + sum(flash.read_us(p) for p in f["expert_pages"])
    return m["expert_calls_per_token"] * (1 - arm["expert_hit_rate"]) * one / 1e3


def a0(m, flash, groups):
    arm, f, layers = m["A0"], m["flash"], m["attention_layers"]
    cost = lambda c: flash.read_us(c["pages"]) + c["overhead_us"]
    host = arm["host_attention_ms_by_groups"][str(groups)]
    parts = dict(qkv_and_attention=grouped_attention_us([cost(c) for c in f["qkv_groups"][str(groups)]], host * 1e3 / layers) * layers / 1e3 + arm["alignment_ms"],
                 w_o=cost(f["w_o"]) * layers / 1e3, cold_experts=experts_ms(m, arm, flash),
                 resident_experts=arm["host_resident_experts_ms"], other=arm["host_other_ms"])
    return sum(parts.values()), parts


def a1(m, flash):
    arm = m["A1"]
    parts = dict(qkv_and_attention=arm["host_qkv_ms"] + arm["host_attention_ms"], w_o=arm["host_w_o_ms"],
                 cold_experts=experts_ms(m, arm, flash), resident_experts=arm["host_resident_experts_ms"], other=arm["host_other_ms"])
    return sum(parts.values()), parts


def table():
    data = json.loads((HERE / "data/qwen3_deepseek.json").read_text())
    for name, m in data.items():
        if name.startswith("_"):
            continue
        for mode, flash in MODES.items():
            by_groups = {g: a0(m, flash, g)[0] for g in (1, 2, 4)}
            best = min(by_groups, key=by_groups.get)
            t1, p1 = a1(m, flash)
            t0, p0 = a0(m, flash, best)
            yield dict(model=name, flash=mode, A0_ms=round(t0, 2), A0_head_groups=best, A1_ms=round(t1, 2), speedup=round(t0 / t1, 3),
                       A0_4_groups_ms=round(by_groups[4], 2), speedup_vs_4_groups=round(by_groups[4] / t1, 3),
                       **{f"A0_{k}_ms": round(v, 2) for k, v in p0.items()}, **{f"A1_{k}_ms": round(v, 2) for k, v in p1.items()})


if __name__ == "__main__":
    rows = list(table())
    with open(HERE / "results/a0_a1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:17s} {r['flash']:12s} A0 {r['A0_ms']:7.2f} ms ({r['A0_head_groups']} group)  A1 {r['A1_ms']:7.2f} ms  speedup {r['A0_ms'] / r['A1_ms']:.2f}x  (A0 with 4 groups: {r['A0_4_groups_ms'] / r['A1_ms']:.2f}x)")
