"""Phase 7 (P7-K2) verification tests for scripts/k2_demo_runner.py."""

from __future__ import annotations

from pathlib import Path

from scripts.k2_demo_runner import run_k2_demo


def test_k2_demo_runner_executes_all_real_offline_scenarios() -> None:
    report = run_k2_demo(include_optional_pilot_samples=False)
    scenarios = report["scenarios"]

    assert report["offline_mode"] == "1"
    # US-02 classical scenarios
    assert scenarios["sift_copy_move_basic"]["finding_count"] >= 2
    assert scenarios["sift_copy_move_rotated_30deg"]["finding_count"] >= 2
    assert scenarios["sift_copy_move_scaled_125pct"]["finding_count"] >= 2
    assert scenarios["sift_copy_move_multi_region"]["finding_count"] >= 4
    assert scenarios["sift_clean_control"]["status"] == "ok"
    assert scenarios["sift_clean_control"]["finding_count"] == 0
    assert scenarios["sift_low_texture_uncertain"]["status"] == "uncertain"

    # US-03 independent real offline AI models
    ai_models = scenarios["ai_offline_independent_models"]["ai_models"]
    assert [m["name"] for m in ai_models] == ["convnext_ai_detector", "vit_nyuad_ai_detector"]
    assert all(m["status"] in ("ok", "uncertain") and m["score"] is not None for m in ai_models)

    # Partial fault isolation preserves second AI model, SIFT, and K1 metadata
    iso = scenarios["ai_partial_fault_isolation"]
    assert iso["metadata_status"] == "ok"
    assert iso["classical_status"] == "ok"
    assert iso["classical_finding_count"] >= 2
    by_name = {m["name"]: m for m in iso["ai_models"]}
    assert by_name["convnext_ai_detector"]["status"] == "error"
    assert by_name["convnext_ai_detector"]["score"] is None
    assert by_name["vit_nyuad_ai_detector"]["status"] in ("ok", "uncertain")
    assert by_name["vit_nyuad_ai_detector"]["score"] is not None

    # Missing weights produce graceful unavailable without crashing or downloading
    missing = scenarios["ai_missing_weights_graceful"]["ai_models"]
    assert all(m["status"] == "unavailable" and m["score"] is None and m["label"] is None for m in missing)


def test_k2_demo_runner_handles_missing_cache_gracefully(tmp_path: Path) -> None:
    report = run_k2_demo(cache_dir=str(tmp_path), include_optional_pilot_samples=False)
    ai_models = report["scenarios"]["ai_offline_independent_models"]["ai_models"]
    assert all(m["status"] == "unavailable" and m["score"] is None for m in ai_models)
    # Classical SIFT still succeeds even when AI weights are absent
    assert report["scenarios"]["sift_copy_move_basic"]["finding_count"] >= 2
