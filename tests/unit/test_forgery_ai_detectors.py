"""Phase 3 (P3-K2) unit and real-model CPU inference tests for US-03 AI detectors.

Tests are explicitly separated into:
- `test_unit_*`: Isolated unit tests (label math, missing/corrupt weights, fault
  isolation, protocol/export checks) using controlled stubs or empty temp caches.
- `test_real_models_*`: Real offline CPU inference using the actual pinned
  ConvNeXt (CNN) and NYUAD ViT weights from the external local Hugging Face cache.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

import backend.forgery as forgery_pkg
from backend.forgery.ai_detectors import (
    DEFAULT_CONVNEXT_SPEC,
    DEFAULT_VIT_NYUAD_SPEC,
    AIModelSpec,
    HuggingFaceAIForgeryAnalyzer,
    _classify_score,
    _compute_synthetic_score,
    _resolve_label_index,
    create_ai_analyzers,
)
from backend.schemas.analysis import ImageInfo, ModuleStatus
from backend.schemas.interfaces import AIForgeryAnalyzer


def _encode(img: Image.Image, fmt: str = "PNG", **kwargs) -> tuple[bytes, ImageInfo]:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    raw = buf.getvalue()
    info = ImageInfo(
        format=fmt.upper(),
        width=img.width,
        height=img.height,
        file_size_bytes=len(raw),
        is_animated=bool(kwargs.get("save_all", False)),
        frame_analyzed=0 if fmt.upper() == "GIF" else None,
    )
    return raw, info


def _make_natural_like_gradient_image(width: int = 320, height: int = 240) -> Image.Image:
    """Deterministic smooth camera-like gradient + noise image (no personal data)."""
    rng = np.random.default_rng(2026)
    y_grad = np.linspace(40, 200, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(30, 180, width, dtype=np.float32)[None, :]
    r = np.clip(y_grad + rng.normal(0, 6, (height, width)), 0, 255)
    g = np.clip((x_grad + y_grad) * 0.5 + rng.normal(0, 6, (height, width)), 0, 255)
    b = np.clip(x_grad + rng.normal(0, 6, (height, width)), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_synthetic_geometric_art_image(width: int = 320, height: int = 240) -> Image.Image:
    """Deterministic sharp synthetic procedural graphic image (no personal data)."""
    img = Image.new("RGB", (width, height), color=(18, 22, 40))
    draw = ImageDraw.Draw(img)
    for step in range(0, width, 24):
        draw.ellipse((step - 16, 20, step + 32, height - 20), outline=(255, step % 255, 200), width=3)
    draw.rectangle((70, 55, 250, 185), fill=(240, 60, 140), outline=(255, 255, 255), width=4)
    return img


# ---------------------------------------------------------------------------
# Isolated Unit Tests (stub/mock/temp-cache based — clearly separated)
# ---------------------------------------------------------------------------


def test_unit_score_mapping_and_provisional_threshold_bands() -> None:
    # Model A (ConvNeXt): positive_label='FAKE' -> score = P(FAKE)
    conv_score = _compute_synthetic_score([0.82, 0.18], {0: "FAKE", 1: "REAL"}, DEFAULT_CONVNEXT_SPEC)
    assert conv_score == pytest.approx(0.82)
    assert _classify_score(conv_score, DEFAULT_CONVNEXT_SPEC) == (ModuleStatus.OK, "elevated_synthetic_signal")

    # Model B (NYUAD ViT): complement_of_label='real' -> score = 1 - P(real)
    vit_score = _compute_synthetic_score([0.05, 0.80, 0.15], {0: "dalle", 1: "real", 2: "sd"}, DEFAULT_VIT_NYUAD_SPEC)
    assert vit_score == pytest.approx(0.20)
    assert _classify_score(vit_score, DEFAULT_VIT_NYUAD_SPEC) == (ModuleStatus.OK, "low_synthetic_signal")

    # Mid-band provisional uncertainty
    assert _classify_score(0.50, DEFAULT_CONVNEXT_SPEC) == (ModuleStatus.UNCERTAIN, "uncertain_signal")

    with pytest.raises(ValueError, match="Expected label"):
        _resolve_label_index({0: "cat", 1: "dog"}, "FAKE")


def test_unit_missing_local_weights_returns_unavailable(tmp_path: Path) -> None:
    # Empty cache_dir forces local_files_only=True miss -> UNAVAILABLE (score=None, label=None)
    analyzers = create_ai_analyzers(cache_dir=str(tmp_path))
    assert len(analyzers) == 2

    raw, info = _encode(_make_natural_like_gradient_image(), "PNG")
    for analyzer in analyzers:
        assert isinstance(analyzer, AIForgeryAnalyzer)
        result = analyzer.analyze(raw, info)
        assert result.status == ModuleStatus.UNAVAILABLE
        assert result.score is None
        assert result.label is None
        assert result.error_detail is not None and "model_weights_not_found_locally" in result.error_detail
        assert analyzer.load_count == 1


def test_unit_corrupt_weights_or_bad_config_returns_error() -> None:
    def _corrupt_loader(_spec: AIModelSpec):
        raise RuntimeError("corrupt checkpoint header")

    analyzer = HuggingFaceAIForgeryAnalyzer(DEFAULT_CONVNEXT_SPEC, loader=_corrupt_loader)
    raw, info = _encode(_make_natural_like_gradient_image(), "PNG")

    r1 = analyzer.analyze(raw, info)
    r2 = analyzer.analyze(raw, info)
    assert r1.status == ModuleStatus.ERROR
    assert r1.score is None
    assert r1.label is None
    assert r1.error_detail == "model_load_error:RuntimeError"
    assert r2.status == ModuleStatus.ERROR
    # Terminal load error is cached so repeated requests do not retry infinitely
    assert analyzer.load_count == 1


def test_unit_inference_runtime_error_and_corrupt_image_isolated() -> None:
    class _DummyProc:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 224, 224))}

    class _CrashingModel:
        config = SimpleNamespace(id2label={0: "FAKE", 1: "REAL"})

        def __call__(self, **_kwargs):
            raise RuntimeError("simulated runtime OOM")

    analyzer = HuggingFaceAIForgeryAnalyzer(
        DEFAULT_CONVNEXT_SPEC,
        loader=lambda _spec: (_DummyProc(), _CrashingModel()),
    )

    # Corrupt image bytes -> ERROR with score=None, label=None
    dummy_info = ImageInfo(format="PNG", width=64, height=64)
    bad_img_res = analyzer.analyze(b"not-an-image", dummy_info)
    assert bad_img_res.status == ModuleStatus.ERROR
    assert bad_img_res.score is None
    assert bad_img_res.label is None
    assert bad_img_res.error_detail == "image_decode_error:ImageLoadError"

    # Runtime exception inside model forward pass -> ERROR with score=None, label=None
    raw, info = _encode(_make_natural_like_gradient_image(), "PNG")
    crash_res = analyzer.analyze(raw, info)
    assert crash_res.status == ModuleStatus.ERROR
    assert crash_res.score is None
    assert crash_res.label is None
    assert crash_res.error_detail == "inference_error:RuntimeError"


def test_unit_package_export_isolation_preserved() -> None:
    # K2 activation: both factories are exported from backend.forgery.__init__
    assert callable(getattr(forgery_pkg, "create_classical_analyzer", None))
    assert callable(getattr(forgery_pkg, "create_ai_analyzers", None))


# ---------------------------------------------------------------------------
# Real Model Offline CPU Inference Tests (actual pinned weights, no mocks)
# ---------------------------------------------------------------------------


def test_real_models_offline_cpu_inference_jpeg_png_and_gif(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    analyzers = create_ai_analyzers()
    assert len(analyzers) == 2
    assert analyzers[0].model_name == "convnext_ai_detector"
    assert analyzers[1].model_name == "vit_nyuad_ai_detector"

    natural_jpeg, nat_info = _encode(_make_natural_like_gradient_image(), "JPEG", quality=92)
    synth_png, syn_info = _encode(_make_synthetic_geometric_art_image(), "PNG")

    # Multi-frame animated GIF to confirm first-frame policy works for AI analyzers too
    f0 = _make_natural_like_gradient_image(256, 256)
    f1 = _make_synthetic_geometric_art_image(256, 256)
    gif_buf = io.BytesIO()
    f0.save(gif_buf, format="GIF", save_all=True, append_images=[f1], duration=80, loop=0)
    gif_bytes = gif_buf.getvalue()
    gif_info = ImageInfo(
        format="GIF",
        width=256,
        height=256,
        file_size_bytes=len(gif_bytes),
        is_animated=True,
        frame_analyzed=0,
    )

    for raw, info in [(natural_jpeg, nat_info), (synth_png, syn_info), (gif_bytes, gif_info)]:
        results = [a.analyze(raw, info) for a in analyzers]
        assert len(results) == 2
        assert results[0].name != results[1].name
        for res in results:
            assert res.status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
            assert res.score is not None and 0.0 <= res.score <= 1.0
            assert res.label in ("low_synthetic_signal", "uncertain_signal", "elevated_synthetic_signal")
            assert res.threshold == pytest.approx(0.65)
            assert res.score_meaning is not None and "kanıt" in res.score_meaning.lower()
            assert res.model_version is not None
            assert res.error_detail is None


def test_real_models_concurrent_access_loads_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    analyzers = create_ai_analyzers()
    raw, info = _encode(_make_natural_like_gradient_image(), "PNG")

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(analyzer.analyze, raw, info)
            for analyzer in analyzers
            for _ in range(3)
        ]
        outputs = [f.result() for f in futures]

    assert len(outputs) == 6
    assert all(r.status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN) for r in outputs)
    assert all(r.score is not None and 0.0 <= r.score <= 1.0 for r in outputs)
    # Thread-safe single-load guarantee: each model loaded exactly once
    assert analyzers[0].load_count == 1
    assert analyzers[1].load_count == 1
