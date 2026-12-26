#!/usr/bin/env python3
"""Verify offline MegaMoE precompilation preserves W4A8 and covers W8A8 profiles."""

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))
from precompile_deepgemm import _build_w4a8_moe_tasks, _build_w8a8_moe_tasks


def test_w4a8_offline_requests_keep_legacy_defaults():
    calls = []
    dg = SimpleNamespace(_C=SimpleNamespace(compile_mega_moe_offline=lambda **kw: calls.append(kw)))
    tasks = _build_w4a8_moe_tasks(dg)
    for _, compile_kernel in tasks:
        compile_kernel()
    assert len(calls) == 232
    assert {p["num_ranks"] for p in calls} == {8, 16, 32, 64, 128}
    assert {(p["num_experts"], p["num_topk"]) for p in calls} == {(384, 6), (400, 6), (416, 6), (128, 3)}
    assert any(p["base_num_experts"] == 384 for p in calls)
    assert all(not p.get("routed_fp8", False) and "cann_compatible" not in p for p in calls)


def test_w8a8_offline_requests_cover_glm_pd_and_latency_modes():
    calls = []
    dg = SimpleNamespace(_C=SimpleNamespace(compile_mega_moe_offline=lambda **kw: calls.append(kw)))
    tasks = _build_w8a8_moe_tasks(dg)
    for _, compile_kernel in tasks:
        compile_kernel()
    assert len({name for name, _ in tasks}) == len(calls) == 126
    assert {p["num_ranks"] for p in calls} == {8, 16, 32}
    assert all(p["routed_fp8"] is True and "cann_compatible" not in p for p in calls)
    assert all(
        p["hidden"] == 6144
        and p["intermediate_hidden"] == 2048
        and p["num_experts"] == 256
        and p["num_topk"] == 8
        for p in calls
    )
    # Must cover GLM-5.4/5.2 Decode mnbt=360 and Prefill mnbt=16384/32768
    for required_cap in (360, 4096, 16384, 32768):
        assert any(p["num_ranks"] == 16 and p["num_max_tokens_per_rank"] == required_cap for p in calls)
    assert {(p["num_shared_experts"], p["low_latency"]) for p in calls} == {
        (0, False),
        (0, True),
        (1, False),
        (1, True),
    }
    assert all(p["num_max_tokens_per_rank"] <= 4096 for p in calls if p["low_latency"])
