"""Phase 5 (P5-K2) White-Box branch & boundary-value tests for backend/forgery.

Exercises decision branches, threshold boundaries, geometric edge cases,
missing/corrupt weight classification, timeout budgets, and preload paths
without modifying any K1/K3 code or relaxing assertions.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from backend.forgery.ai_detectors import (
    DEFAULT_CONVNEXT_SPEC,
    DEFAULT_VIT_NYUAD_SPEC,
    AIModelSpec,
    HuggingFaceAIForgeryAnalyzer,
    _classify_score,
    _compute_synthetic_score,
    _is_missing_cache_error,
    _load_hf_artifacts,
    create_ai_analyzers,
)
from backend.forgery.classical_sift import (
    SiftCopyMoveAnalyzer,
    SiftCopyMoveConfig,
    _bbox_iou,
    _filter_mirror_matches,
    _filter_non_self_matches,
    _is_valid_mirror_affine,
    _points_to_bbox,
)
from backend.forgery.image_loader import LoadedImage
from backend.schemas.analysis import ImageInfo, ModuleStatus


def _png_bytes(width: int = 320, height: int = 240, seed: int = 31) -> tuple[bytes, ImageInfo]:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, ImageInfo(format="PNG", width=width, height=height, file_size_bytes=len(raw))


# ---------------------------------------------------------------------------
# White-Box: AI Detector Threshold Boundaries & Error Branches (Unit / Mock)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "expected_status", "expected_label"),
    [
        (0.0, ModuleStatus.OK, "low_synthetic_signal"),
        (0.3499, ModuleStatus.OK, "low_synthetic_signal"),
        (0.35, ModuleStatus.UNCERTAIN, "uncertain_signal"),
        (0.50, ModuleStatus.UNCERTAIN, "uncertain_signal"),
        (0.65, ModuleStatus.UNCERTAIN, "uncertain_signal"),
        (0.6501, ModuleStatus.OK, "elevated_synthetic_signal"),
        (1.0, ModuleStatus.OK, "elevated_synthetic_signal"),
    ],
)
def test_wb_ai_threshold_boundary_values(
    score: float,
    expected_status: ModuleStatus,
    expected_label: str,
) -> None:
    status, label = _classify_score(score, DEFAULT_CONVNEXT_SPEC)
    assert status == expected_status
    assert label == expected_label


def test_wb_ai_score_clamping_and_out_of_range_index() -> None:
    # Out-of-bounds probabilities clamped safely to [0.0, 1.0]
    assert _compute_synthetic_score([1.25, -0.25], {0: "FAKE", 1: "REAL"}, DEFAULT_CONVNEXT_SPEC) == 1.0
    assert _compute_synthetic_score([-0.10, 1.10], {0: "FAKE", 1: "REAL"}, DEFAULT_CONVNEXT_SPEC) == 0.0
    # Complement mode (NYUAD ViT)
    assert _compute_synthetic_score([0.1, 0.35, 0.55], {0: "dalle", 1: "real", 2: "sd"}, DEFAULT_VIT_NYUAD_SPEC) == 0.65

    # Logits shorter than id2label index -> ValueError
    with pytest.raises(ValueError, match="out of range"):
        _compute_synthetic_score([0.5], {0: "dalle", 1: "real", 2: "sd"}, DEFAULT_VIT_NYUAD_SPEC)


def test_wb_missing_cache_error_classification_branches() -> None:
    assert _is_missing_cache_error(FileNotFoundError("weights missing")) is True

    class LocalEntryNotFoundError(Exception):
        pass

    assert _is_missing_cache_error(LocalEntryNotFoundError("not cached")) is True
    assert _is_missing_cache_error(OSError("Cannot find the requested files in the local cache")) is True
    assert _is_missing_cache_error(OSError("correct path to a directory containing preprocessor_config.json")) is True
    assert _is_missing_cache_error(RuntimeError("corrupt tensor checksum")) is False


def test_wb_ai_loader_unsupported_processor_and_missing_id2label() -> None:
    bad_spec = AIModelSpec(
        model_name="bad_proc",
        repo_id="org/model",
        revision="deadbeef",
        architecture="Test",
        model_version="v0",
        processor_kind="unknown_proc",  # type: ignore[arg-type]
        score_mode="positive_label",
        target_label="FAKE",
        score_meaning="test",
    )
    with pytest.raises(ValueError, match="Unsupported processor_kind"):
        _load_hf_artifacts(bad_spec)

    # Model loaded without id2label -> isolated as ERROR (score=None, label=None)
    missing_cfg_analyzer = HuggingFaceAIForgeryAnalyzer(
        DEFAULT_CONVNEXT_SPEC,
        loader=lambda _spec: (object(), SimpleNamespace(config=SimpleNamespace(id2label={}))),
    )
    raw, info = _png_bytes()
    res = missing_cfg_analyzer.analyze(raw, info)
    assert res.status == ModuleStatus.ERROR
    assert res.score is None
    assert res.label is None
    assert res.error_detail == "model_load_error:ValueError"


def test_wb_ai_preload_missing_cache_isolates_both_models(tmp_path: Path) -> None:
    analyzers = create_ai_analyzers(cache_dir=str(tmp_path), preload=True)
    assert len(analyzers) == 2
    assert all(a.load_count == 1 for a in analyzers)

    raw, info = _png_bytes()
    for a in analyzers:
        res = a.analyze(raw, info)
        assert res.status == ModuleStatus.UNAVAILABLE
        assert res.score is None and res.label is None
        # Cached failure prevents redundant reload attempts
        assert a.load_count == 1


# ---------------------------------------------------------------------------
# White-Box: Classical SIFT Algorithm Branches & Geometric Edge Cases
# ---------------------------------------------------------------------------


def test_wb_sift_points_to_bbox_zero_span_guard() -> None:
    loaded = LoadedImage(
        rgb=np.zeros((100, 100, 3), dtype=np.uint8),
        gray=np.zeros((100, 100), dtype=np.uint8),
        original_width=100,
        original_height=100,
        work_width=100,
        work_height=100,
        scale_x=1.0,
        scale_y=1.0,
        detected_format="PNG",
        frame_analyzed=None,
    )
    # Single identical point with zero padding must still yield strict x2>x1, y2>y1
    pts = np.array([[50.0, 50.0], [50.0, 50.0]], dtype=np.float32)
    bx1, by1, bx2, by2 = _points_to_bbox(pts, loaded, padding_px=0.0)
    assert bx2 > bx1 and by2 > by1


def test_wb_sift_filter_non_self_matches_dedup_and_ratio_branches() -> None:
    kp = (
        SimpleNamespace(pt=(10.0, 10.0)),
        SimpleNamespace(pt=(12.0, 12.0)),  # too close (< min_spatial_dist)
        SimpleNamespace(pt=(100.0, 100.0)),  # valid far match
        SimpleNamespace(pt=(200.0, 200.0)),  # second far match
    )
    knn = [
        [
            SimpleNamespace(trainIdx=0, distance=0.0),    # self -> skipped
            SimpleNamespace(trainIdx=1, distance=1.0),    # too close -> skipped
            SimpleNamespace(trainIdx=2, distance=10.0),   # best
            SimpleNamespace(trainIdx=3, distance=40.0),   # second -> ratio 0.25 < 0.75 -> accept
        ],
        [],
        [
            SimpleNamespace(trainIdx=2, distance=0.0),
            SimpleNamespace(trainIdx=0, distance=8.0),    # reverse pair with smaller distance -> dedup keeps min
            SimpleNamespace(trainIdx=3, distance=40.0),
        ],
        [
            SimpleNamespace(trainIdx=3, distance=0.0),
            SimpleNamespace(trainIdx=2, distance=39.0),
            SimpleNamespace(trainIdx=0, distance=40.0),   # ratio 0.975 >= 0.75 -> rejected
        ],
    ]
    pairs = _filter_non_self_matches(kp, knn, min_spatial_dist=16.0, ratio_threshold=0.75)
    assert pairs == [(0, 2, 8.0)]


def test_wb_sift_ransac_none_and_small_span_and_loop_timeout_branches() -> None:
    raw, info = _png_bytes(width=400, height=300, seed=51)
    analyzer = SiftCopyMoveAnalyzer(
        SiftCopyMoveConfig(min_keypoints=10, min_matches_for_geometry=4, min_inliers=4, ratio_threshold=0.95)
    )

    # Branch 1: estimateAffinePartial2D returns None -> clean OK with no findings
    with patch("cv2.estimateAffinePartial2D", return_value=(None, None)):
        res_none = analyzer.analyze(raw, info)
    assert res_none.status == ModuleStatus.OK
    assert res_none.findings == []

    # Branch 2: RANSAC returns inliers clustered into a tiny span (< min_region_span_px) -> skipped cleanly
    fake_pairs = [(i, i + 1, 1.0) for i in range(6)]
    fake_kps = tuple(SimpleNamespace(pt=(10.0 + (i % 2) * 0.2, 10.0 + (i % 2) * 0.2)) for i in range(12))
    fake_desc = np.ones((12, 128), dtype=np.float32)

    class _TinySpanSIFT:
        def detectAndCompute(self, _gray, _mask):
            return fake_kps, fake_desc

    with (
        patch("cv2.SIFT_create", return_value=_TinySpanSIFT()),
        patch("backend.forgery.classical_sift._filter_non_self_matches", return_value=fake_pairs),
        patch(
            "cv2.estimateAffinePartial2D",
            return_value=(np.eye(2, 3, dtype=np.float32), np.ones((6, 1), dtype=np.uint8)),
        ),
    ):
        res_tiny = SiftCopyMoveAnalyzer(
            SiftCopyMoveConfig(min_keypoints=10, min_matches_for_geometry=4, min_inliers=4)
        ).analyze(raw, info)
    assert res_tiny.status == ModuleStatus.OK
    assert res_tiny.findings == []

    # Branch 3: Time budget expires inside RANSAC loop (after SIFT extraction) -> UNCERTAIN
    ticks = iter([0.0, 1.0, 30.0])
    with (
        patch("backend.forgery.classical_sift.time.perf_counter", side_effect=lambda: next(ticks, 30.0)),
        patch("backend.forgery.classical_sift._filter_non_self_matches", return_value=fake_pairs),
    ):
        res_loop_timeout = SiftCopyMoveAnalyzer(
            SiftCopyMoveConfig(min_keypoints=10, min_matches_for_geometry=4, time_budget_seconds=5.0)
        ).analyze(raw, info)
    assert res_loop_timeout.status == ModuleStatus.UNCERTAIN
    assert res_loop_timeout.findings == []


def test_wb_mirror_affine_validation_iou_and_filter_guards() -> None:
    # _bbox_iou edge cases
    assert _bbox_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert _bbox_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)
    assert _bbox_iou((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 15.0, 10.0)) == pytest.approx(1.0 / 3.0)

    # _is_valid_mirror_affine: positive det (rotation) rejected; pure reflection accepted
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    mirror = np.array([[-1.0, 0.0, 500.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    too_small = np.array([[-0.2, 0.0, 100.0], [0.0, 0.2, 0.0]], dtype=np.float32)
    sheared = np.array([[-2.0, 0.0, 100.0], [0.0, 0.8, 0.0]], dtype=np.float32)
    assert _is_valid_mirror_affine(rot) is False
    assert _is_valid_mirror_affine(mirror) is True
    assert _is_valid_mirror_affine(too_small) is False
    assert _is_valid_mirror_affine(sheared) is False

    # _filter_mirror_matches dedup + ratio + spatial distance branches
    kp_orig = (
        SimpleNamespace(pt=(50.0, 100.0)),
        SimpleNamespace(pt=(349.0, 100.0)),
        SimpleNamespace(pt=(200.0, 100.0)),
    )
    # work_width=400 -> flipped x=50 maps back to x=349; flipped x=349 maps back to x=50
    kp_flip = (
        SimpleNamespace(pt=(50.0, 100.0)),   # -> orig (349, 100)
        SimpleNamespace(pt=(349.0, 100.0)),  # -> orig (50, 100)
        SimpleNamespace(pt=(199.0, 100.0)),  # -> orig (200, 100) (too close to orig[2])
    )
    knn = [
        [SimpleNamespace(trainIdx=0, distance=12.0), SimpleNamespace(trainIdx=1, distance=50.0)],  # accepted
        [SimpleNamespace(trainIdx=1, distance=8.0), SimpleNamespace(trainIdx=0, distance=50.0)],   # reverse, smaller dist -> wins dedup
        [SimpleNamespace(trainIdx=2, distance=5.0), SimpleNamespace(trainIdx=0, distance=50.0)],   # distance 0 < min_spatial_dist -> skipped
    ]
    pairs = _filter_mirror_matches(
        kp_orig,
        kp_flip,
        knn,
        work_width=400,
        min_spatial_dist=20.0,
        ratio_threshold=0.75,
    )
    assert len(pairs) == 1
    assert pairs[0][2] == 8.0
