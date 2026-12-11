"""Check offline requests preserve W4A8 and separately cover W8A8 variants."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from precompile_deepgemm import _build_w4a8_moe_tasks, _build_w8a8_moe_tasks


def test_w4a8_offline_requests_keep_legacy_defaults():
    calls = []
    dg = SimpleNamespace(_C=SimpleNamespace(compile_mega_moe_offline=lambda **kw: calls.append(kw)))
    for _, compile_kernel in _build_w4a8_moe_tasks(dg):
        compile_kernel()
    assert {p["num_ranks"] for p in calls} == {8, 16, 32, 64, 128}
    assert {(p["num_experts"], p["num_topk"]) for p in calls} == {(384, 6), (128, 3)}
    assert any(p["base_num_experts"] == 384 for p in calls)
    assert all(not p.get("routed_fp8", False) and not p.get("cann_compatible", False) for p in calls)


def test_w8a8_offline_requests_cover_both_shared_and_latency_modes():
    calls = []
    dg = SimpleNamespace(_C=SimpleNamespace(compile_mega_moe_offline=lambda **kw: calls.append(kw)))
    tasks = _build_w8a8_moe_tasks(dg)
    for _, compile_kernel in tasks:
        compile_kernel()
    assert len({name for name, _ in tasks}) == len(calls)
    assert {p["num_ranks"] for p in calls} == {8, 16}
    assert all(p["routed_fp8"] and p["cann_compatible"] for p in calls)
    assert all(p["hidden"] == 6144 and p["intermediate_hidden"] == 2048 for p in calls)
    assert {(p["num_shared_experts"], p["low_latency"]) for p in calls} == {
        (0, False), (0, True), (1, False), (1, True)
    }
    assert all(p["num_max_tokens_per_rank"] <= 4096 for p in calls if p["low_latency"])
