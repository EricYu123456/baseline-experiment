"""Draw the paired Host/Flash decode breakdowns from the actual replay, in ms/token."""
import argparse
import csv
from html import escape
import json
from math import isclose
from statistics import mean

from a0_a1 import MAIN, SCENARIOS, reports
from routing import HERE, models

PLOTS = {MAIN.name: ("aif_minus", "AiF−−"), "full_AiF": ("aif_full", "完整 AiF")}
SCENES = tuple(s for s in SCENARIOS if s.name in PLOTS)


def breakdown(m, scene, arm, records):
    """Keep the scheduled per-layer overlap. A max of mean FFN times would be wrong."""
    def avg(key):
        return mean(r[key + "_ms"] for r in records)

    on_flash = arm == "A0"
    groups, = {r["groups"] for r in records}
    qkv, handoff, attn = (avg(k) for k in ("qkv", "handoff", "attention"))
    ow, oa = avg("qkv_handoff_overlap"), avg("qkv_attention_overlap")
    if not isclose(qkv + handoff + attn - ow - oa, avg("qkv_attention"), abs_tol=1e-8):
        raise ValueError("unbalanced QKV and attention stage")
    wo = avg("wo")
    host = avg("hot_shared") + avg("activation")
    flash = avg("cold_commands")
    overlap = avg("overlap")
    other = avg("router_merge") + avg("dense") + avg("other")
    total = avg("tpot")
    host_idle = total - (attn + host + other + (0 if on_flash else qkv + wo))
    flash_idle = total - (flash + (qkv + wo if on_flash else 0))
    # A handoff is always idle for Host. Only its exposed portion leaves Flash idle too.
    if not isclose(host_idle + flash_idle + overlap + oa, total + handoff - ow, abs_tol=1e-8):
        raise ValueError("unbalanced Host/Flash time")
    return dict(model=m.name, scenario=scene.name, arm=arm, groups=groups, tpot_ms=total, qkv_ms=qkv,
                handoff_ms=handoff, attention_ms=attn, qkv_handoff_overlap_ms=ow,
                qkv_attention_overlap_ms=oa, wo_ms=wo, host_ffn_ms=host,
                flash_ffn_ms=flash, ffn_overlap_ms=overlap, other_host_ms=other,
                host_idle_ms=host_idle, host_idle_pct=host_idle * 100 / total,
                flash_idle_ms=flash_idle, flash_idle_pct=flash_idle * 100 / total)


def breakdowns():
    records = reports(detail_scenarios=SCENES)["requests"]
    return [breakdown(m, s, a, [r for r in records
                               if (r["model"], r["scenario"], r["arm"]) == (m.name, s.name, a)])
            for s in SCENES for m in models() for a in ("A0", "A1")]


def lanes(row):
    """Compact all layers by operation, preserving busy, idle and simultaneous service."""
    q, wait, att, wo, host, flash, overlap, other = (
        row[name + "_ms"] for name in ("qkv", "handoff", "attention", "wo", "host_ffn",
                                       "flash_ffn", "ffn_overlap", "other_host"))
    if row["arm"] == "A0":
        # Split Host service at the end of Flash QKV. Aggregate by activity on each
        # side of this boundary, retaining the simulated overlap even across groups.
        ow, oa = row["qkv_handoff_overlap_ms"], row["qkv_attention_overlap_ms"]
        h = [("idle", q - ow - oa), ("handoff", ow), ("attention", oa),
             ("handoff", wait - ow), ("attention", att - oa), ("idle", wo)]
        f = [("qkv", q), ("idle", wait + att - ow - oa), ("wo", wo)]
    else:
        h = [("qkv", q), ("attention", att), ("wo", wo)]
        f = [("idle", q + att + wo)]
    # Host-only FFN service first, then parallel work, then Flash-only service.
    h += [("ffn", host), ("idle", flash - overlap), ("other", other)]
    f += [("idle", host - overlap), ("ffn", flash), ("idle", other)]
    for name, segments in (("host", h), ("flash", f)):
        compact = []
        for key, value in segments:
            if value < -1e-8:
                raise ValueError(f"negative {name} segment")
            if value <= 1e-10:
                continue
            if compact and key == compact[-1][0]:
                compact[-1] = (key, compact[-1][1] + value)
            else:
                compact.append((key, value))
        yield name, compact


W, H = 1720, 922
LEFT, SPAN, BAR = 236, 1208, 47
INK, MUTED, RULE = "#192331", "#506073", "#d7dfe8"
COLORS = {"qkv": "#ff813a", "attention": "#08b697", "wo": "#ab4016", "ffn": "#2173ce",
          "other": "#526071", "idle": "#e1e6ed", "handoff": "url(#wait)"}
LABELS = {"qkv": "QKV", "attention": "Attention", "wo": "Wₒ", "ffn": "Expert FFN",
          "other": "Host 其他工作", "idle": "閒置", "handoff": "Host 交接等待（計入閒置）"}
CALLOUT = {"qkv": "#a44004", "attention": "#007763", "wo": "#9f360f",
           "ffn": "#175ca6", "other": "#465568", "handoff": "#695092"}


def text(x, y, value, size, color=INK, bold=False, align="start"):
    weight = 700 if bold else 400
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{align}">{escape(str(value))}</text>')


def rect(x, y, w, h, fill, radius=4, stroke="none"):
    return (f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.2f}" '
            f'rx="{min(radius, w/2):.2f}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')


def callouts(labels, y):
    """Spread labels for narrow blocks, keeping their leaders in the same order."""
    centers = []
    for x, key, value in labels:
        centers.append(max(x, centers[-1] + 78 if centers else x))
    if centers:
        # Slide each cluster back over its blocks, without moving isolated labels.
        end = len(centers) - 1
        for i in reversed(range(len(centers))):
            if not i or centers[i] - centers[i-1] > 78.01:
                delta = (centers[end] - labels[end][0]) / 2
                for j in range(i, end + 1):
                    centers[j] -= delta
                end = i - 1
    for (x, key, value), dest in zip(labels, centers):
        color = CALLOUT[key]
        yield (f'<path d="M{x:.2f} {y-1} L{x:.2f} {y-6} L{dest:.2f} {y-14}" '
               f'stroke="{color}" stroke-width="1.6" stroke-linecap="round" fill="none"/>')
        yield text(dest, y-19, f"{value:.2f}", 20, color, True, "middle")


def draw_pair(row, y, scale):
    total = row["tpot_ms"]
    yield text(32, y+39, row["arm"], 33, bold=True)
    yield text(32, y+76, f"{total:.2f} ms", 24)
    for lane, blocks in lanes(row):
        top = y if lane == "host" else y + BAR + 3
        baseline = top + BAR/2 + 8
        yield text(213, baseline, lane.capitalize(), 24, align="end")
        x = LEFT
        labels = []
        for key, value in blocks:
            width = scale * value
            mid = x + width/2
            yield f'<g><title>{LABELS[key]} · {value:.4f} ms</title>'
            yield rect(x, top, width, BAR, COLORS[key], stroke="white")
            if key == "idle":
                if width > 148:
                    yield text(mid, baseline, "idle", 23, MUTED, align="middle")
            elif key == "handoff":
                pass  # label the total per model above the lane
            elif width < 48 and lane == "host":
                labels.append((mid, key, value))
            else:
                color = INK if key in ("qkv", "attention") else "#fff"
                size = 16 if width < 48 else 19 if width < 68 else 24
                yield text(mid, top + BAR/2 + size*.35, f"{value:.2f}", size, color, True, "middle")
            x += width
            yield '</g>'
        if lane == "host":
            yield from callouts(labels, y)
        idle, pct = row[lane + "_idle_ms"], row[lane + "_idle_pct"]
        yield text(x+16, baseline, f"閒置 {idle:.2f} ms ({pct:.1f}%)", 21, MUTED)


def figure(rows, scene):
    _, name = PLOTS[scene.name]
    title = name + "   每個 token 的解碼時間"
    meta = json.loads((HERE / "data/routes/manifest.json").read_text())
    n_in, n_out = meta["input"], meta["output"]
    scale = SPAN / max(r["tpot_ms"] for r in rows)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'font-family="Liberation Sans, Arial, Noto Sans CJK TC, sans-serif" role="img">',
           f'<title>{title}</title>',
           '<desc>Qwen3 和 DeepSeek 的 A0、A1 單步耗時。上下兩排分別表示 Host 和 Flash，可同時工作。</desc>',
           '<defs><pattern id="wait" patternUnits="userSpaceOnUse" width="8" height="8" patternTransform="rotate(35)">'
           '<rect width="8" height="8" fill="#eee9fa"/><rect width="3" height="8" fill="#9c8abd"/></pattern></defs>',
           rect(0, 0, W, H, "#fff", radius=0),
           text(32, 51, title, 36, bold=True),
           text(W-32, 50, f"Q8_0   ·   EPYC 9354，12 核心   ·   模擬 DDR5 {scene.ddr_gbs:g} GB/s   ·   {n_in:,} in / {n_out:,} out   ·   ms/token",
                22, MUTED, align="end")]
    for key, x in zip(COLORS, (33, 181, 386, 522, 742, 996, 1154)):
        out += [rect(x, 80, 30, 22, COLORS[key]), text(x+41, 99, LABELS[key], 21)]
    for i, m in enumerate(models()):
        a0, a1 = (r for r in rows if r["model"] == m.name)
        start = 124 + 355 * i
        t0, t1 = a0["tpot_ms"], a1["tpot_ms"]
        out += [rect(32, start, W-64, 1.5, RULE, 0),
                text(32, start+44, m.name, 32, bold=True),
                text(360, start+43, f"A0 · {a0['groups']} 組 head", 22, MUTED, True),
                text(518, start+43, f"Attention 共 {a0['attention_ms']:.2f} ms", 21, CALLOUT["attention"]),
                text(763, start+43, f"交接共 {a0['handoff_ms']:.2f} ms", 21, CALLOUT["handoff"]),
                text(946, start+43, f"FFN 重疊 {a0['ffn_overlap_ms']:.2f} / {a1['ffn_overlap_ms']:.2f} ms", 21, MUTED),
                text(W-32, start+44, f"A1 每步省下 {t0-t1:.2f} ms   (−{100*(1-t1/t0):.1f}%)", 24,
                     "#164e89", True, "end")]
        for j, row in enumerate((a0, a1)):
            out.extend(draw_pair(row, start + 95 + 144*j, scale))
    out += [rect(32, 836, W-64, 1.5, RULE, 0),
            text(32, 872, "各層依工作類型彙總。A0 的綠色依是否與 QKV 重疊分段，紫色斜線為 Host 等待。藍色相疊處為並行 FFN，標題依 A0 / A1 順序列出重疊時間。", 20, MUTED),
            text(32, 903, f"每個模型取三筆請求的平均，每筆重播 {n_out-1:,} 步。Host attention 依 KV 長度採用 CPU 實測值並校正分組成本。每步總時間為估算，不含 prefill 與補讀。", 20, MUTED),
            '</svg>']
    return "\n".join(out) + "\n"


def export(path):
    """Optional high-resolution PNG and vector PDF via librsvg and Cairo."""
    import cairo
    import gi
    gi.require_version("Rsvg", "2.0")
    from gi.repository import Rsvg
    handle = Rsvg.Handle.new_from_file(str(path))
    area = Rsvg.Rectangle()
    area.width, area.height = W, H
    for ext, factor in (("png", 2), ("pdf", .75)):
        target = str(path.with_suffix("." + ext))
        surface = (cairo.ImageSurface(cairo.FORMAT_ARGB32, W * factor, H * factor) if ext == "png"
                   else cairo.PDFSurface(target, W * factor, H * factor))
        context = cairo.Context(surface)
        context.scale(factor, factor)
        handle.render_document(context, area)
        if ext == "png":
            surface.write_to_png(target)
        surface.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="also render PNG and PDF using Cairo and librsvg")
    args = parser.parse_args()
    rows = breakdowns()
    folder = HERE / "results"
    with (folder / "decode_breakdown.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    for scene in SCENES:
        path = folder / (PLOTS[scene.name][0] + ".svg")
        path.write_text(figure([r for r in rows if r["scenario"] == scene.name], scene), encoding="utf-8")
        if args.export:
            export(path)
