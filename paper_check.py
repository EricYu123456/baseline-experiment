"""Predict the AiF paper's Figure 16 (tokens/s) for its eight models, before and after calibration.

Before: one host rate for all models (median implied by the In-Memory bars), all free DRAM holds FFN weights.
After:  host-side settings are tuned per model to bring AiF-- and AiF within 5%. This is a fit, not a blind test.
"""
import csv
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

from aif_timing import AIF, AIF_MINUS, HANDOFF_US, Q8, command_us, grouped_attention_us

HERE = Path(__file__).parent
GIB = 2 ** 30
PEAK_GBS = 86.4         # DDR5 peak in the paper
OVERHEAD_US = 15.0      # per command, from our NVMeVirt measurements
CONTEXT = 512           # our assumption; the paper does not give a length


class Model:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        h, width = spec["hidden"], spec["head_dim"]
        self.qkv_rows, self.wo_cols = width * (spec["heads"] + 2 * spec["kv_heads"]), width * spec["heads"]
        self.projections = h * (self.qkv_rows + self.wo_cols) * Q8
        self.ffn = spec["ffn_matrices"] * h * spec["ffn"] * Q8
        self.lm_head = h * spec["vocab"] * Q8
        self.kv = 2 * spec["kv_heads"] * width * 2 * CONTEXT      # F16 keys and values of one layer
        self.read = spec["layers"] * (self.projections + spec["active"] * self.ffn + self.kv) + self.lm_head
        self.own_gbs = self.read * spec["in_memory"] / 1e9        # host rate implied by the In-Memory bar


@lru_cache(None)
def ffn_split(hidden, ffn, matrices, flash, gbs):
    """(host share, time in us) for one FFN or expert; host and flash work at the same time."""
    out, one = [], hidden * ffn * Q8
    for i in range(129):
        share = i / 128
        rows, host = round(ffn * (1 - share)), one * share / gbs / 1e3
        up = command_us(hidden, rows * (matrices - 1), flash, OVERHEAD_US)
        down = command_us(rows, hidden, flash, OVERHEAD_US)
        out.append((share, max(host * (matrices - 1), up) + max(host, down)))
    return out


def tokens_per_s(m, flash, gbs, fixed_ms=0.0, dram_gib=8, dram_used=1.0, pinned_layers=0, head_groups=4):
    s, us = m.spec, lambda size: size / gbs / 1e3
    room = ((dram_gib - s["kv_gib"]) * GIB - m.lm_head) * dram_used - pinned_layers * m.projections
    if room < 0:
        raise ValueError(f"{m.name}: pinned projections do not fit")
    limit = room / (s["layers"] * s["experts"] * m.ffn)
    ffn = min(t for share, t in ffn_split(s["hidden"], s["ffn"], s["ffn_matrices"], flash, gbs) if share <= limit + 1e-9)
    qkv = command_us(s["hidden"], m.qkv_rows // head_groups, flash, OVERHEAD_US)
    in_flash = grouped_attention_us([qkv] * head_groups, us(m.kv), HANDOFF_US) + command_us(m.wo_cols, s["hidden"], flash, OVERHEAD_US)
    on_host = us(m.projections + m.kv)
    total = pinned_layers * on_host + (s["layers"] - pinned_layers) * in_flash + s["layers"] * s["active"] * ffn + us(m.lm_head)
    return 1e3 / (total / 1e3 + fixed_ms)


def calibrated(m):
    """Split the In-Memory time into matrix reads at `gbs` and fixed work, so that bar is still matched."""
    c = dict(m.spec["calibrated"])
    own = min(PEAK_GBS, m.own_gbs)
    gbs = own + (PEAK_GBS - own) * c.pop("peak_share", 0.0)
    fixed = max(0.0, 1e3 / m.spec["in_memory"] - m.read / gbs / 1e6)
    return dict(gbs=gbs, fixed_ms=fixed, **c)


def table():
    models = [Model(n, s) for n, s in json.loads((HERE / "data/paper_models.json").read_text()).items() if not n.startswith("_")]
    pooled = median(m.own_gbs for m in models)
    for m in models:
        c, row = calibrated(m), dict(model=m.name)
        for key, flash in (("aif_minus", AIF_MINUS), ("aif", AIF)):
            paper = m.spec[key]
            before, after = tokens_per_s(m, flash, pooled), tokens_per_s(m, flash, **c)
            row.update({f"{key}_paper": paper, f"{key}_before": round(before, 3), f"{key}_before_err_pct": round(100 * (before / paper - 1), 1),
                        f"{key}_calibrated": round(after, 3), f"{key}_calibrated_err_pct": round(100 * (after / paper - 1), 1)})
        yield dict(row, host_gbs_before=round(pooled, 1), host_gbs=round(c["gbs"], 1), host_fixed_ms=round(c["fixed_ms"], 1), dram_gib=c.get("dram_gib", 8),
                   dram_used=c.get("dram_used", 1.0), pinned_layers=c.get("pinned_layers", 0), layers=m.spec["layers"], head_groups=c.get("head_groups", 4))


if __name__ == "__main__":
    rows = list(table())
    with open(HERE / "results/paper_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:13s}", *(f"{label} paper {r[k + '_paper']:5} before {r[k + '_before_err_pct']:+6.1f}% calibrated {r[k + '_calibrated']:6.3f} ({r[k + '_calibrated_err_pct']:+.1f}%) |" for k, label in (("aif_minus", "AiF--"), ("aif", "AiF"))))
    for k in ("aif_minus", "aif"):
        e = [abs(r[k + "_before_err_pct"]) for r in rows]
        print(k, "mean absolute error before calibration: all 8 models %.0f%%, the 6 that do not fit in DRAM %.0f%%" % (mean(e), mean(e[2:])))
