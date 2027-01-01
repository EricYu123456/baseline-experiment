"""Regression and accounting checks. Requires only the Python standard library."""
import csv
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

import a0_a1 as sim
from aif_timing import PAGE, ceil_div, grouped_attention_schedule
from host_attention import group_factors, measurements
import paper_check
import plot_timing as plot
import vm_trace as vm
from routing import DRAM, HERE, MIB, Request, models, parse_routes, place, q8


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = sim.reports()  # checks every route checksum, ID range and top-k uniqueness
        cls.q, cls.d = models()

    def test_capacity(self):
        for m, n0, n1, kv_mib, proj in ((self.q, 29, 25, 192, 918), (self.d, 28, 27, 60.75, 319.1484375)):
            self.assertEqual(m.projections / MIB, proj)
            for arm, n in (("A0", n0), ("A1", n1)):
                p = place(m, arm, 1024, 1024)
                self.assertEqual(p.hot, n)
                self.assertEqual(p.kv / MIB, kv_mib)
                self.assertLess(p.spare_kv, m.expert * m.routed)
                self.assertGreaterEqual(p.spare_kv, 0)
                self.assertEqual(m.common + m.workspace_mib * MIB + p.projections + p.kv
                                 + n * m.routed * m.expert + p.spare_kv, DRAM)
                self.assertEqual(place(m, arm, 128, 1920), p)
                self.assertLess(place(m, arm, 8192, 8192).hot, n)
                self.assertEqual(place(m, arm, 1024, 1024, DRAM - p.spare_kv - 1).hot, n - 1)
            with self.assertRaises(ValueError):
                place(m, "A1", 1024, 1024, dram=1)

    def test_layer_order_and_invalid_routes(self):
        m = self.d
        # First two positions are prefill. An ID selected only at decode must still be loaded.
        prefix = bytes(range(6)) * m.routed
        step = bytes(range(6, 12)) + bytes(range(6)) * (m.routed - 1)
        seen, decode = parse_routes(m, prefix + prefix + step, 2, 2)
        req = Request("example", 2, 2, 0, seen, decode)
        self.assertEqual(req.hits(7)[0], [1] + [6] * (m.routed - 1))
        p = replace(place(m, "A1", 2, 2), hot=7)
        start = sim.startup(m, sim.MAIN, req, p)
        self.assertEqual(start["retained"], 6*m.routed)
        self.assertEqual(start["missing"], m.routed)
        self.assertAlmostEqual(start["topup_ms"], m.routed * sim.MAIN.load(m.expert) / 1000)
        self.assertEqual(sim.startup(m, sim.MAIN, req, replace(p, hot=6))["topup_ms"], 0)
        for bad in (prefix + step[:-1], prefix + bytes([1]) + step[1:2] + bytes([1]) + step[3:],
                    prefix + bytes([64]) + step[1:]):
            with self.assertRaises(ValueError):
                parse_routes(m, bad, 1, 2)

    def test_shapes_and_scheduling(self):
        self.assertEqual(sim.qkv_rows(self.q, 4), [1280]*4)
        self.assertEqual(sim.qkv_rows(self.d, 4), [1344, 768, 768, 768])
        for m, up, down in ((self.q, 204, 102), (self.d, 374, 187)):
            self.assertEqual(ceil_div(q8(2*m.hidden*m.expert_width), PAGE), up)
            self.assertEqual(ceil_div(q8(m.hidden*m.expert_width), PAGE), down)
            s = sim.MAIN
            cold = sim.moe_layer(m, s, 0)
            hot = sim.moe_layer(m, s, m.top_k)
            mix = sim.moe_layer(m, s, 2)
            self.assertEqual(hot.cold_commands + hot.activation, 0)
            self.assertEqual(cold.hot_shared, sim.host_ffn(m, s, m.shared_width))
            self.assertGreater(cold.activation, 0)
            self.assertAlmostEqual(mix.wall, max(mix.hot_shared, mix.cold_commands) + mix.activation)
            serial = sim.moe_layer(m, replace(s, parallel=False), 2)
            self.assertAlmostEqual(serial.wall - mix.wall, mix.overlap)
            # Taking max after adding across layers would let work cross a layer barrier.
            self.assertGreater(cold.wall + hot.wall, max(cold.hot_shared + hot.hot_shared,
                                                       cold.cold_commands) + cold.activation)

    def test_cpu_profiles_and_groups(self):
        for m, best, averages in (
                (self.q, 4, [8.563357, 9.866730, 11.268562, 12.620215]),
                (self.d, 2, [6.577560, 7.425327, 8.253269, 9.058436])):
            rows = [r for r in self.results["host_attention"] if r["model"] == m.name]
            self.assertEqual([(r["kv_min"], r["kv_max"], r["padded_kv"], r["steps"]) for r in rows],
                             [(1025, 1280, 1280, 768), (1281, 1536, 1536, 768),
                              (1537, 1792, 1792, 768), (1793, 2047, 2048, 765)])
            for r, expected in zip(rows, averages):
                self.assertAlmostEqual(r["host_g1_ms"], expected, places=6)
            scenes = {r["scenario"]: r for r in self.results["analytical"] if r["model"] == m.name}
            self.assertEqual(scenes["AiF--"]["A0_head_groups"], best)
            self.assertEqual(scenes["full_AiF"]["A0_head_groups"], 1)
            for r in scenes.values():
                g = r["A0_head_groups"]
                self.assertAlmostEqual(r["A0_ms"], min(r[f"A0_{i}_groups_ms"] for i in sim.GROUPS))
                self.assertAlmostEqual(r["A0_ms"], r[f"A0_{g}_groups_ms"])
                for arm, count in (("A0", g), ("A1", 1)):
                    host = sum(row["steps"] * row[f"host_g{count}_ms"] for row in rows) / 3069
                    self.assertAlmostEqual(r[arm + "_attention_ms"], host)
                self.assertAlmostEqual(r["A0_handoff_ms"], g * m.layers * r["handoff_us"] / 1000)
                self.assertEqual(r["A1_handoff_ms"], 0)
                self.assertEqual(r["A1_qkv_attention_overlap_ms"], 0)

    def test_mismatched_profiles(self):
        # Never interpolate missing runs or silently fall back to the DDR formula.
        req = Request("inventory", 1024, 64, 0, [], [])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder in ("routes", "attention"):
                (root / folder).mkdir()
            (root / "routes/manifest.json").write_text("{}")
            (root / "attention/manifest.json").write_text('{"routes_manifest_sha256":"wrong"}')
            with self.assertRaisesRegex(ValueError, "same requests"):
                measurements(self.q, [req], root)
            f = root / "incomplete.csv"
            f.write_text("prompt,step,padded,groups,repeat,ns,max_error\ninventory,32,1280,1,0,50,0\n")
            with self.assertRaisesRegex(ValueError, "missing or mismatched"):
                group_factors(f, [req])

    def test_handoff_and_attention_overlap(self):
        # Times in us. In the second example Flash finishes during the first handoff.
        self.assertEqual(grouped_attention_schedule([80], 200, 50), (330, 0, 0))
        self.assertEqual(grouped_attention_schedule([80, 30], 200, 50), (380, 30, 0))
        self.assertEqual(grouped_attention_schedule([80, 90], 200, 50), (380, 50, 40))
        self.assertEqual(grouped_attention_schedule([80, 210], 200, 50), (440, 50, 100))
        self.assertEqual(grouped_attention_schedule([80, 90], 200, 0), (280, 0, 90))

    def test_trace_totals_and_time_accounting(self):
        rows = self.results["requests"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(self.results["layers"]), 2 * 3 * (48 + 26))
        for r in rows:
            m = self.q if r["model"] == self.q.name else self.d
            layers = [l for l in self.results["layers"]
                      if all(l[k] == r[k] for k in ("model", "arm", "prompt"))]
            self.assertEqual([l["layer"] for l in layers], list(range(m.dense_layers, m.layers)))
            self.assertEqual(sum(l["hot_calls"] + l["cold_calls"] for l in layers), 1023*m.routed*m.top_k)
            self.assertEqual(sum(l["missing"] for l in layers), r["missing"])
            self.assertEqual(r["missing"] + r["retained"], m.routed*r["hot_per_layer"])
            self.assertAlmostEqual(100*sum(l["hot_calls"] for l in layers)/(1023*m.top_k*m.routed), r["hit_pct"])
            parts = ["qkv_attention", "wo", "moe", "dense", "other", "router_merge"]
            self.assertAlmostEqual(sum(r[k + "_ms"] for k in parts), r["tpot_ms"])
            self.assertAlmostEqual(r["host_ffn_ms"] + r["cold_commands_ms"] - r["overlap_ms"], r["moe_ms"])
            self.assertGreaterEqual(r["host_ffn_ms"], r["hot_shared_ms"])
            self.assertGreater(r["activation_ms"], 0)
            cpu, = [c for c in self.results["host_cpu"] if c["prompt"] == r["prompt"] and c["model"] == m.name]
            self.assertAlmostEqual(r["router_merge_ms"], cpu["router_ms"]+cpu["merge_ms"])
            self.assertAlmostEqual(r["dense_ms"], cpu["dense_ms"])
            self.assertAlmostEqual(r["other_ms"], cpu["other_ms"])
            if r["arm"] == "A1":
                self.assertAlmostEqual(r["qkv_ms"], cpu["qkv_ms"])
                self.assertAlmostEqual(r["wo_ms"], cpu["wo_ms"])
                self.assertEqual(r["handoff_ms"], 0)
            self.assertAlmostEqual(r["e2e_s"], r["ttft_s"] + r["topup_ms"]/1e3 + 1023*r["tpot_ms"]/1e3)

    def test_scenarios_and_files(self):
        for m in (self.q, self.d):
            rows = {r["scenario"]: r for r in self.results["analytical"] if r["model"] == m.name}
            base = rows["AiF--"]
            self.assertAlmostEqual(base["A0_ms"], min(base[f"A0_{g}_groups_ms"] for g in sim.GROUPS))
            self.assertAlmostEqual(rows["handoff0"]["A1_ms"], base["A1_ms"])
            for arm in ("A0", "A1"):
                time = arm + "_ms"
                self.assertAlmostEqual(rows["serial_FFN"][time] - base[time], base[arm + "_overlap_ms"])
                self.assertGreater(rows["ECC"][time], base[time])
                self.assertGreater(rows["DDR75.6"][time], base[time])
                self.assertTrue(all(r[arm + "_hit_pct"] == base[arm + "_hit_pct"] for r in rows.values()))
        with tempfile.TemporaryDirectory() as d:
            sim.write_reports(self.results, Path(d))
            for name in self.results:
                file = name + ".csv"
                self.assertEqual((Path(d) / file).read_text(), (HERE / "results" / file).read_text(), name)

    def test_vm_profiles_and_selection(self):
        out = self.results
        meta = json.loads((HERE / "data/vm/manifest.json").read_text())
        for name, digest in meta["patches"].items():
            self.assertEqual(vm.digest(HERE / "tools/vm" / name), digest)
        self.assertEqual(len(out["vm_runs"]), 12)
        self.assertEqual(sum(row["gemv"] for row in out["vm_runs"]), 488736)
        self.assertEqual(len(out["vm_gemv"]), 40)
        self.assertEqual(len(out["vm_attention"]), 48)
        self.assertEqual(len(out["vm_ffn"]), 32)
        for r in out["vm_gemv"]:
            self.assertEqual(r["samples"], 180)
            self.assertLessEqual(r["p10_us"], r["median_us"])
            self.assertLessEqual(r["median_us"], r["p90_us"])
        for r in out["a0_a1"] + out["vm_boots"]:
            g = r["A0_head_groups"]
            self.assertAlmostEqual(r["A0_ms"], min(r[f"A0_{i}_groups_ms"] for i in sim.GROUPS))
            self.assertAlmostEqual(r["A0_ms"], r[f"A0_{g}_groups_ms"])
        for r in out["a0_a1"]:
            m = self.q if r["model"] == self.q.name else self.d
            g = r["A0_head_groups"]
            self.assertAlmostEqual(r["A0_handoff_ms"], g * m.layers * r["handoff_us"] / 1000)
            taps = [p for p in out["vm_attention"] if p["model"] == m.name and
                    p["scenario"] == r["scenario"] and p["groups"] == g]
            self.assertEqual(len(taps), 4)
            for k in ("wo", "qkv", "attention", "handoff", "qkv_attention_overlap", "qkv_handoff_overlap"):
                expected = sum(p[k+"_ms"]*(255 if p["padded_kv"] == 2048 else 256) for p in taps)/1023
                self.assertAlmostEqual(r["A0_"+k+"_ms"], expected)
        for r in out["vm_ffn"]:
            self.assertAlmostEqual(r["saved_us"], r["host_only_us"]+r["cold_only_us"]-r["concurrent_us"])
            self.assertAlmostEqual(r["concurrent_us"], r["host_ffn_us"]+r["commands_us"]-r["overlap_us"])
            if r["cold"] == 0:
                self.assertEqual(r["cold_only_us"], 0)
                self.assertEqual(r["overlap_us"], 0)

    def test_measured_timeline(self):
        # Group two is ready while the host is still working on group one.
        p = vm.timeline(2, 16000, [100, 2000, 3000, 9000, 2200, 7000, 9500, 13000])
        self.assertEqual(p, vm.Pipeline(16, 7, 1.5, 9.5, 3, 1, 4, 6.7))
        with self.assertRaisesRegex(ValueError, "non-causal"):
            vm.timeline(1, 2000, [0, 1000, 800, 1500])
        with self.assertRaisesRegex(ValueError, "non-causal"):
            vm.timeline(2, 16000, [100, 2000, 3000, 9000, 2200, 7000, 8100, 13000])

    def test_decode_figures(self):
        rows = plot.breakdowns()
        self.assertEqual(len(rows), 8)
        summary = {(r["model"], r["scenario"]): r for r in self.results["a0_a1"]}
        with (HERE / "results/decode_breakdown.csv").open(newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [
                {k: str(round(v, 6) if isinstance(v, float) else v) for k, v in row.items()} for row in rows])
        for r in rows:
            base = summary[r["model"], r["scenario"]]
            arm = r["arm"]
            self.assertAlmostEqual(r["tpot_ms"], base[arm + "_ms"])
            ow, oa = r["qkv_handoff_overlap_ms"], r["qkv_attention_overlap_ms"]
            self.assertAlmostEqual(r["qkv_ms"] + r["handoff_ms"] + r["attention_ms"] - ow - oa,
                                   base[arm + "_qkv_attention_ms"])
            self.assertEqual(r["groups"], base["A0_head_groups"] if arm == "A0" else 0)
            self.assertAlmostEqual(r["host_ffn_ms"] + r["flash_ffn_ms"] - r["ffn_overlap_ms"],
                                   base[arm + "_moe_ms"])
            intervals = {}
            concurrent = {"handoff": 0, "attention": 0}
            for lane, blocks in plot.lanes(r):
                end = idle = 0
                for key, ms in blocks:
                    self.assertGreater(ms, 0)
                    if key in ("idle", "handoff"):
                        idle += ms
                    if key in concurrent:
                        self.assertEqual(lane, "host")
                        if arm == "A0":
                            concurrent[key] += max(0, min(end + ms, r["qkv_ms"]) - end)
                    if key in ("qkv", "wo"):
                        self.assertEqual(lane, "flash" if arm == "A0" else "host")
                    if key == "ffn":
                        intervals[lane] = (end, end + ms)
                    end += ms
                self.assertAlmostEqual(end, r["tpot_ms"])
                self.assertAlmostEqual(idle, r[lane + "_idle_ms"])
                self.assertAlmostEqual(100 * idle / end, r[lane + "_idle_pct"])
            self.assertAlmostEqual(concurrent["handoff"], ow)
            self.assertAlmostEqual(concurrent["attention"], oa)
            h, f = intervals["host"], intervals["flash"]
            self.assertAlmostEqual(min(h[1], f[1]) - max(h[0], f[0]), base[arm + "_overlap_ms"])
        for scene in plot.SCENES:
            svg = plot.figure([r for r in rows if r["scenario"] == scene.name], scene)
            ElementTree.fromstring(svg)
            file = HERE / "results" / (plot.PLOTS[scene.name][0] + ".svg")
            self.assertEqual(file.read_text(encoding="utf-8"), svg)

    def test_paper_comparison_unchanged(self):
        check = list(paper_check.table())
        self.assertEqual(len(check), 8)
        self.assertTrue(all(abs(r[f"{k}_calibrated_err_pct"]) <= 5 for r in check for k in ("aif_minus", "aif")))
        with (HERE / "results/paper_check.csv").open(newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [{k: str(v) for k, v in row.items()} for row in check])


if __name__ == "__main__":
    unittest.main()
