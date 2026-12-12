"""Phase 3 (P3-K2) injected API integration tests for real SIFT + 2 real AI models.

Connects K2's real SIFT analyzer and two independent offline AI analyzers
(ConvNeXt CNN + NYUAD ViT) to K1's FastAPI + ServiceRegistry + AnalysisService
via dependency injection without modifying any K1 files.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.config import AppSettings
from backend.app.main import create_app
from backend.app.registry import ModulesStatusResponse, ServiceRegistry
from backend.app.services import AnalysisService
from backend.forgery.ai_detectors import (
    DEFAULT_CONVNEXT_SPEC,
    DEFAULT_VIT_NYUAD_SPEC,
    AIModelSpec,
    HuggingFaceAIForgeryAnalyzer,
    create_ai_analyzers,
)
from backend.forgery.classical_sift import create_classical_analyzer
from backend.schemas.analysis import AnalysisResponse, ModuleStatus


def _make_copy_move_png_bytes() -> bytes:
    rng = np.random.default_rng(909)
    arr = rng.integers(35, 220, size=(480, 640, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    src_box = (40, 50, 200, 210)
    for _ in range(14):
        px = int(rng.integers(50, 180))
        py = int(rng.integers(60, 190))
        col = tuple(int(c) for c in rng.integers(10, 250, size=3))
        draw.rectangle((px, py, px + 14, py + 14), fill=col, outline=(255, 255, 255))
    draw.line((48, 200, 192, 58), fill=(250, 20, 20), width=3)
    img.paste(img.crop(src_box), (390, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _missing_other_modules(name: str):
    raise ModuleNotFoundError(name=name)


def test_real_models_api_integration_with_sift_and_two_ai_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Isolate K2 SIFT+AI integration test from K3 package presence/weights
    registry = ServiceRegistry.build(
        module_importer=_missing_other_modules,
        classical_analyzer=create_classical_analyzer(),
        ai_analyzers=create_ai_analyzers(),
    )
    service = AnalysisService(settings=AppSettings(module_timeout_seconds=30.0), registry=registry)
    client = TestClient(create_app(analysis_service=service))

    # /api/modules shows K1 + K2 (classical + ai_models) as real, K3 mock in isolated mode
    mod_resp = client.get("/api/modules")
    assert mod_resp.status_code == 200
    parsed_mods = ModulesStatusResponse.model_validate(mod_resp.json())
    by_key = {m.key: m for m in parsed_mods.modules}
    assert by_key["classical"].mode == "real"
    assert by_key["ai_models"].mode == "real"
    assert by_key["person_age"].mode == "mock"

    # /api/analyze executes real K1 metadata + real K2 SIFT + 2 real K2 AI models
    resp = client.post(
        "/api/analyze",
        files={"file": ("copy_move.png", _make_copy_move_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    assert data.metadata.status == ModuleStatus.OK
    assert data.classical.status == ModuleStatus.OK
    assert data.classical.algorithm == "SIFT"
    assert len(data.classical.findings) >= 2

    assert len(data.ai_models) == 2
    assert {m.name for m in data.ai_models} == {"convnext_ai_detector", "vit_nyuad_ai_detector"}
    for model_res in data.ai_models:
        assert model_res.status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
        assert model_res.score is not None and 0.0 <= model_res.score <= 1.0
        assert model_res.label is not None
        assert model_res.error_detail is None


def test_real_models_partial_ai_failure_preserves_second_model_sift_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Model A has missing weights (empty cache_dir -> UNAVAILABLE); Model B runs real offline ViT
    missing_convnext = HuggingFaceAIForgeryAnalyzer(
        AIModelSpec(**{**DEFAULT_CONVNEXT_SPEC.__dict__, "cache_dir": str(tmp_path)})
    )
    real_vit = HuggingFaceAIForgeryAnalyzer(DEFAULT_VIT_NYUAD_SPEC)

    registry = ServiceRegistry.build(
        classical_analyzer=create_classical_analyzer(),
        ai_analyzers=(missing_convnext, real_vit),
    )
    service = AnalysisService(registry=registry)
    client = TestClient(create_app(analysis_service=service))

    resp = client.post(
        "/api/analyze",
        files={"file": ("copy_move.png", _make_copy_move_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    # K1 metadata and K2 SIFT remain completely unaffected
    assert data.metadata.status == ModuleStatus.OK
    assert data.classical.status == ModuleStatus.OK
    assert len(data.classical.findings) >= 2

    by_name = {m.name: m for m in data.ai_models}
    assert by_name["convnext_ai_detector"].status == ModuleStatus.UNAVAILABLE
    assert by_name["convnext_ai_detector"].score is None
    assert by_name["convnext_ai_detector"].label is None

    assert by_name["vit_nyuad_ai_detector"].status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
    assert by_name["vit_nyuad_ai_detector"].score is not None
    assert 0.0 <= by_name["vit_nyuad_ai_detector"].score <= 1.0


def test_api_modules_with_injected_k2_and_real_k3_discovery() -> None:
    # Real discovery picks up merged K3 while K2 SIFT+AI are injected
    registry = ServiceRegistry.build(
        classical_analyzer=create_classical_analyzer(),
        ai_analyzers=create_ai_analyzers(),
    )
    client = TestClient(create_app(analysis_service=AnalysisService(registry=registry)))
    parsed_mods = ModulesStatusResponse.model_validate(client.get("/api/modules").json())
    by_key = {m.key: m for m in parsed_mods.modules}

    assert parsed_mods.has_mock_modules is False
    assert by_key["validation"].mode == "real"
    assert by_key["metadata"].mode == "real"
    assert by_key["classical"].mode == "real"
    assert by_key["ai_models"].mode == "real"
    assert by_key["person_age"].mode == "real"
