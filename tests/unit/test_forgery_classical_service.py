"""Phase 2 (P2-K2) comprehensive unit tests for SIFT classical forgery service (US-02).

Covers rotated, scaled, brightness-shifted, multi-region copy-move cases,
small/low-texture images, dimension mismatches, bbox clamping, time budgets,
and factory isolation (not yet exported from backend.forgery.__init__).
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageEnhance

import backend.forgery as forgery_pkg
from backend.forgery.classical_sift import (
    SiftCopyMoveAnalyzer,
    SiftCopyMoveConfig,
    create_classical_analyzer,
)
from backend.forgery.image_loader import (
    ImageLoadError,
    LoadedImage,
    load_image_for_forgery,
    map_bbox_to_original,
)
from backend.schemas.analysis import ImageInfo, ModuleStatus
from backend.schemas.interfaces import ClassicalForgeryAnalyzer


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


def _make_base_scene(width: int = 720, height: int = 540, seed: int = 123) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for idx in range(40):
        cx = int(rng.integers(25, width - 25))
        cy = int(rng.integers(25, height - 25))
        r = int(rng.integers(8, 24))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        if idx % 2 == 0:
            draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(15, 15, 15))
        else:
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(240, 240, 240))
    return img


def _stamp_rich_patch(img: Image.Image, box: tuple[int, int, int, int], seed: int) -> None:
    """Draw distinctive geometric features inside `box` so SIFT has dense keypoints."""
    rng = np.random.default_rng(seed)
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    for i in range(14):
        px = int(rng.integers(x1 + 12, x2 - 18))
        py = int(rng.integers(y1 + 12, y2 - 18))
        s = int(rng.integers(8, 18))
        col = tuple(int(c) for c in rng.integers(10, 250, size=3))
        if i % 3 == 0:
            draw.rectangle((px, py, px + s, py + s), fill=col, outline=(255, 255, 255))
        elif i % 3 == 1:
            draw.ellipse((px, py, px + s, py + s), fill=col, outline=(0, 0, 0))
        else:
            draw.polygon([(px, py + s), (px + s // 2, py), (px + s, py + s)], fill=col, outline=(250, 250, 10))
    draw.line((x1 + 8, y1 + h - 8, x2 - 8, y1 + 8), fill=(240, 30, 30), width=3)


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def test_rotated_copy_move_region_detected() -> None:
    img = _make_base_scene(720, 540, seed=11)
    src_box = (40, 50, 220, 230)
    _stamp_rich_patch(img, src_box, seed=21)

    patch = img.crop(src_box).convert("RGBA")
    rotated = patch.rotate(30, expand=True, resample=Image.Resampling.BICUBIC)
    dst_origin = (410, 220)
    img.paste(rotated, dst_origin, rotated)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + rotated.width, dst_origin[1] + rotated.height)

    raw, info = _encode(img, "PNG")
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    assert result.algorithm == "SIFT"
    assert len(result.findings) >= 2
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src_box) for b in bboxes)
    assert any(_overlaps(b, dst_box) for b in bboxes)


def test_scaled_copy_move_region_detected() -> None:
    img = _make_base_scene(760, 560, seed=12)
    src_box = (40, 40, 210, 210)
    _stamp_rich_patch(img, src_box, seed=22)

    patch = img.crop(src_box)
    scaled_w = int(round(patch.width * 1.25))
    scaled_h = int(round(patch.height * 1.25))
    scaled = patch.resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
    dst_origin = (450, 260)
    img.paste(scaled, dst_origin)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + scaled_w, dst_origin[1] + scaled_h)

    raw, info = _encode(img, "PNG")
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    assert len(result.findings) >= 2
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src_box) for b in bboxes)
    assert any(_overlaps(b, dst_box) for b in bboxes)


def test_brightness_adjusted_copy_move_region_detected() -> None:
    img = _make_base_scene(720, 540, seed=13)
    src_box = (50, 60, 220, 230)
    _stamp_rich_patch(img, src_box, seed=23)

    bright_patch = ImageEnhance.Brightness(img.crop(src_box)).enhance(1.18)
    dst_origin = (440, 260)
    img.paste(bright_patch, dst_origin)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + 170, dst_origin[1] + 170)

    raw, info = _encode(img, "JPEG", quality=92)
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    assert len(result.findings) >= 2
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src_box) for b in bboxes)
    assert any(_overlaps(b, dst_box) for b in bboxes)


def test_multiple_distinct_copy_move_regions_detected() -> None:
    img = _make_base_scene(840, 620, seed=14)
    src1 = (30, 30, 190, 190)
    dst1_origin = (600, 40)
    dst1 = (600, 40, 760, 200)

    src2 = (40, 380, 200, 540)
    dst2_origin = (590, 390)
    dst2 = (590, 390, 750, 550)

    _stamp_rich_patch(img, src1, seed=24)
    _stamp_rich_patch(img, src2, seed=25)

    img.paste(img.crop(src1), dst1_origin)
    img.paste(img.crop(src2), dst2_origin)

    raw, info = _encode(img, "PNG")
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    # Iterative RANSAC should detect at least 2 copy-move pairs (4 findings)
    assert len(result.findings) >= 4
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src1) for b in bboxes)
    assert any(_overlaps(b, dst1) for b in bboxes)
    assert any(_overlaps(b, src2) for b in bboxes)
    assert any(_overlaps(b, dst2) for b in bboxes)


def test_small_and_low_texture_image_returns_uncertain() -> None:
    small = Image.new("RGB", (48, 48), color=(180, 180, 180))
    draw = ImageDraw.Draw(small)
    draw.rectangle((12, 12, 36, 36), fill=(175, 175, 175))
    raw, info = _encode(small, "PNG")

    result = create_classical_analyzer().analyze(raw, info)
    assert result.status == ModuleStatus.UNCERTAIN
    assert result.findings == []


def test_dimension_mismatch_with_image_info_returns_error() -> None:
    img = _make_base_scene(200, 150, seed=15)
    raw, _ = _encode(img, "PNG")
    mismatched_info = ImageInfo(format="PNG", width=400, height=300, file_size_bytes=len(raw))

    with pytest.raises(ImageLoadError):
        load_image_for_forgery(raw, image_info=mismatched_info)

    result = create_classical_analyzer().analyze(raw, mismatched_info)
    assert result.status == ModuleStatus.ERROR
    assert result.findings == []
    assert result.error_detail is not None and "do not match" in result.error_detail


def test_image_loader_edge_cases_and_bbox_clamping() -> None:
    img = _make_base_scene(100, 80, seed=16)
    raw, info = _encode(img, "PNG")

    with pytest.raises(ValueError, match="max_analysis_dim must be positive"):
        load_image_for_forgery(raw, image_info=info, max_analysis_dim=0)

    loaded = LoadedImage(
        rgb=np.zeros((80, 100, 3), dtype=np.uint8),
        gray=np.zeros((80, 100), dtype=np.uint8),
        original_width=100,
        original_height=80,
        work_width=100,
        work_height=80,
        scale_x=1.0,
        scale_y=1.0,
        detected_format="PNG",
        frame_analyzed=None,
    )

    with pytest.raises(ValueError, match="Invalid working bbox"):
        map_bbox_to_original((50.0, 10.0, 50.0, 40.0), loaded)

    # Clamping when box sits beyond the right/bottom edge
    clamped_far = map_bbox_to_original((120.0, 90.0, 130.0, 100.0), loaded)
    assert clamped_far == (99.0, 79.0, 100.0, 80.0)

    # Clamping when box sits at negative coordinates before origin
    clamped_neg = map_bbox_to_original((-20.0, -10.0, -5.0, -2.0), loaded)
    assert clamped_neg == (0.0, 0.0, 1.0, 1.0)


def test_time_budget_exceeded_returns_uncertain_safely() -> None:
    img = _make_base_scene(400, 300, seed=17)
    raw, info = _encode(img, "PNG")

    tight_analyzer = SiftCopyMoveAnalyzer(SiftCopyMoveConfig(time_budget_seconds=0.0))
    result = tight_analyzer.analyze(raw, info)
    assert result.status == ModuleStatus.UNCERTAIN
    assert result.findings == []
    assert result.message is not None and "zaman bütçesi" in result.message.lower()


def test_factory_protocol_and_package_export_isolation() -> None:
    analyzer = create_classical_analyzer()
    assert isinstance(analyzer, ClassicalForgeryAnalyzer)
    assert analyzer.algorithm_name == "SIFT"

    # K2 activation: both factory functions are exported from backend.forgery.__init__
    assert callable(getattr(forgery_pkg, "create_classical_analyzer", None))
    assert callable(getattr(forgery_pkg, "create_ai_analyzers", None))


def test_horizontally_mirrored_copy_move_region_detected() -> None:
    img = _make_base_scene(760, 520, seed=18)
    src_box = (40, 120, 230, 320)
    _stamp_rich_patch(img, src_box, seed=28)

    flipped = img.crop(src_box).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    dst_origin = (510, 130)
    img.paste(flipped, dst_origin)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + 190, dst_origin[1] + 200)

    raw, info = _encode(img, "PNG")
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    assert result.algorithm == "SIFT"
    assert len(result.findings) >= 2
    assert "aynalanmış copy-paste" in (result.message or "").lower()
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src_box) for b in bboxes)
    assert any(_overlaps(b, dst_box) for b in bboxes)


def test_vertically_mirrored_copy_move_region_detected() -> None:
    img = _make_base_scene(760, 560, seed=19)
    src_box = (50, 40, 240, 230)
    _stamp_rich_patch(img, src_box, seed=29)

    flipped = img.crop(src_box).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    dst_origin = (470, 310)
    img.paste(flipped, dst_origin)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + 190, dst_origin[1] + 190)

    raw, info = _encode(img, "PNG")
    result = create_classical_analyzer().analyze(raw, info)

    assert result.status == ModuleStatus.OK
    assert len(result.findings) >= 2
    assert "copy-paste" in (result.message or "").lower()
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert any(_overlaps(b, src_box) for b in bboxes)
    assert any(_overlaps(b, dst_box) for b in bboxes)
