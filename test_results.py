"""Checks that the code still gives the numbers in README.md. Run: python test_results.py"""
import a0_a1
import paper_check

SPEEDUP = {("Qwen3-30B", "AiF"): 1.07, ("Qwen3-30B", "AiF--"): 1.29, ("Qwen3-30B", "AiF-- + ECC"): 1.34,
           ("DeepSeek-V2-Lite", "AiF"): 1.08, ("DeepSeek-V2-Lite", "AiF--"): 1.20, ("DeepSeek-V2-Lite", "AiF-- + ECC"): 1.23}

rows = list(a0_a1.table())
assert {(r["model"], r["flash"]): round(r["speedup"], 2) for r in rows} == SPEEDUP
for r in rows:
    for arm in ("A0", "A1"):
        assert abs(sum(v for k, v in r.items() if k in {f"{arm}_{p}_ms" for p in ("qkv_and_attention", "w_o", "cold_experts", "resident_experts", "other")}) - r[f"{arm}_ms"]) < 0.05

check = list(paper_check.table())
assert len(check) == 8
assert all(abs(r[f"{k}_calibrated_err_pct"]) <= 5 for r in check for k in ("aif_minus", "aif"))
print("ok")
