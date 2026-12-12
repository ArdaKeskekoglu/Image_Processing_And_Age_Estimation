"""Phase 5 (P5-K2) STD scenario verification suite for US-02 and US-03.

Maps directly to docs/11-std-kayit.md scenarios T05–T08 via injected K1 FastAPI
app using real SIFT and real offline ConvNeXt (CNN) + NYUAD (ViT) analyzers.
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
from backend.app.registry import ServiceRegistry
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


def _client_with_real_k2(*, ai_analyzers=None) -> TestClient:
    registry = ServiceRegistry.build(
        classical_analyzer=create_classical_analyzer(),
        ai_analyzers=ai_analyzers if ai_analyzers is not None else create_ai_analyzers(),
    )
    service = AnalysisService(settings=AppSettings(module_timeout_seconds=30.0), registry=registry)
    return TestClient(create_app(analysis_service=service))


def _copy_move_png() -> bytes:
    rng = np.random.default_rng(5051)
    arr = rng.integers(35, 220, size=(480, 640, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    src = (40, 50, 200, 210)
    for _ in range(14):
        px = int(rng.integers(50, 180))
        py = int(rng.integers(60, 190))
        col = tuple(int(c) for c in rng.integers(10, 250, size=3))
        draw.rectangle((px, py, px + 14, py + 14), fill=col, outline=(255, 255, 255))
    draw.line((48, 200, 192, 58), fill=(250, 20, 20), width=3)
    img.paste(img.crop(src), (390, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_std_t05_us02_copy_move_detected_with_algorithm_and_bboxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = _client_with_real_k2()
    resp = client.post("/api/analyze", files={"file": ("t05.png", _copy_move_png(), "image/png")})
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    assert data.classical.status == ModuleStatus.OK
    assert data.classical.algorithm == "SIFT"
    assert data.classical.match_count is not None and data.classical.match_count >= 8
    assert len(data.classical.findings) >= 2
    assert all(f.bbox is not None for f in data.classical.findings)


def test_std_t06_us02_low_texture_returns_uncertain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = _client_with_real_k2()
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(135, 135, 135)).save(buf, format="PNG")

    resp = client.post("/api/analyze", files={"file": ("t06.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())
    assert data.classical.status == ModuleStatus.UNCERTAIN
    assert data.classical.findings == []


def test_std_t07_us03_two_independent_real_ai_models_return_separate_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = _client_with_real_k2()
    resp = client.post("/api/analyze", files={"file": ("t07.png", _copy_move_png(), "image/png")})
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    assert len(data.ai_models) == 2
    names = [m.name for m in data.ai_models]
    assert names == ["convnext_ai_detector", "vit_nyuad_ai_detector"]
    for model in data.ai_models:
        assert model.status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
        assert model.score is not None and 0.0 <= model.score <= 1.0
        assert model.label is not None
        assert model.score_meaning is not None
        assert model.threshold is not None


def test_std_t08_us03_single_ai_model_failure_preserves_other_model_and_modules(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Model A fails (corrupt/broken loader -> ERROR); Model B runs real offline ViT
    broken_cnn = HuggingFaceAIForgeryAnalyzer(
        DEFAULT_CONVNEXT_SPEC,
        loader=lambda _spec: (_ for _ in ()).throw(RuntimeError("simulated corrupt checkpoint")),
    )
    real_vit = HuggingFaceAIForgeryAnalyzer(DEFAULT_VIT_NYUAD_SPEC)

    client = _client_with_real_k2(ai_analyzers=(broken_cnn, real_vit))
    resp = client.post("/api/analyze", files={"file": ("t08.png", _copy_move_png(), "image/png")})
    assert resp.status_code == 200
    data = AnalysisResponse.model_validate(resp.json())

    by_name = {m.name: m for m in data.ai_models}
    assert by_name["convnext_ai_detector"].status == ModuleStatus.ERROR
    assert by_name["convnext_ai_detector"].score is None
    assert by_name["convnext_ai_detector"].label is None

    assert by_name["vit_nyuad_ai_detector"].status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
    assert by_name["vit_nyuad_ai_detector"].score is not None
    assert data.classical.status == ModuleStatus.OK
    assert data.metadata.status == ModuleStatus.OK
