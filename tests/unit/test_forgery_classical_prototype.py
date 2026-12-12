"""Phase 1 (P1-K2) deterministic unit tests for SIFT copy-move prototype (US-02).

All synthetic test images are generated procedurally in memory (zero personal
data, zero external downloads, deterministic seeds).
"""

from __future__ import annotations

import io
import time
import tracemalloc

import numpy as np
import pytest
from PIL import Image, ImageDraw

from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.forgery.classical_sift import SiftCopyMoveAnalyzer, SiftCopyMoveConfig
from backend.forgery.image_loader import (
    ImageLoadError,
    load_image_for_forgery,
    map_bbox_to_original,
)
from backend.schemas.analysis import ImageInfo, ModuleStatus
from backend.schemas.interfaces import ClassicalForgeryAnalyzer


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> tuple[bytes, ImageInfo]:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    raw = buf.getvalue()
    info = ImageInfo(
        format=fmt.upper(),
        width=img.width,
        height=img.height,
        file_size_bytes=len(raw),
        is_animated=bool(save_kwargs.get("save_all", False)),
        frame_analyzed=0 if fmt.upper() == "GIF" else None,
    )
    return raw, info


def _make_textured_scene(width: int = 640, height: int = 480, seed: int = 42) -> Image.Image:
    """Create a deterministic, rich non-repeating textured scene (no personal data)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Add unique geometric landmarks across the canvas so SIFT has rich distinct features
    for idx in range(36):
        cx = int(rng.integers(25, width - 25))
        cy = int(rng.integers(25, height - 25))
        r = int(rng.integers(8, 26))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        if idx % 3 == 0:
            draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(10, 10, 10))
        elif idx % 3 == 1:
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(245, 245, 245))
        else:
            draw.polygon(
                [(cx, cy - r), (cx + r, cy + r // 2), (cx - r, cy + r)],
                fill=color,
                outline=(20, 20, 20),
            )
    return img


def _make_copy_move_scene(
    width: int = 640,
    height: int = 480,
    src_box: tuple[int, int, int, int] = (50, 60, 210, 220),
    dst_origin: tuple[int, int] = (380, 230),
    seed: int = 101,
) -> Image.Image:
    """Create a controlled copy-move image by cloning a textured patch to a distant region."""
    img = _make_textured_scene(width=width, height=height, seed=seed)
    # Enrich the source patch with distinctive deterministic shapes so SIFT keypoints are dense
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = src_box
    pw, ph = x2 - x1, y2 - y1
    for step in range(0, min(pw, ph), 22):
        draw.rectangle(
            (x1 + step // 2, y1 + step // 2, x1 + step // 2 + 16, y1 + step // 2 + 16),
            fill=((step * 7) % 255, (step * 13 + 80) % 255, (255 - step * 5) % 255),
            outline=(255, 255, 255),
        )
    draw.line((x1 + 10, y1 + ph - 10, x2 - 10, y1 + 10), fill=(250, 20, 20), width=3)
    draw.ellipse((x1 + pw // 3, y1 + ph // 4, x1 + 2 * pw // 3, y1 + 3 * ph // 4), outline=(15, 240, 15), width=3)

    patch = img.crop(src_box)
    img.paste(patch, dst_origin)
    return img


def _make_repetitive_pattern_scene(width: int = 640, height: int = 480, tile_size: int = 48) -> Image.Image:
    """Create a uniform natural-like repeating grid (e.g. bricks/tiles) with many identical tiles."""
    rng = np.random.default_rng(7)
    tile_arr = rng.integers(40, 210, size=(tile_size, tile_size, 3), dtype=np.uint8)
    tile = Image.fromarray(tile_arr, mode="RGB")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((4, 4, tile_size - 5, tile_size - 5), outline=(20, 20, 20), width=2)
    draw.line((6, 6, tile_size - 6, tile_size - 6), fill=(240, 240, 240), width=2)

    canvas = Image.new("RGB", (width, height))
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            canvas.paste(tile, (x, y))
    return canvas


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def test_controlled_copy_move_detected_with_valid_bboxes() -> None:
    src_box = (50, 60, 210, 220)
    dst_origin = (380, 230)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + 160, dst_origin[1] + 160)

    img = _make_copy_move_scene(src_box=src_box, dst_origin=dst_origin)
    raw, info = _encode_image(img, fmt="PNG")

    analyzer = SiftCopyMoveAnalyzer()
    assert isinstance(analyzer, ClassicalForgeryAnalyzer)

    result = analyzer.analyze(raw, info)
    assert result.status == ModuleStatus.OK
    assert result.algorithm == "SIFT"
    assert result.keypoint_count is not None and result.keypoint_count >= 50
    assert result.match_count is not None and result.match_count >= 8
    assert len(result.findings) == 2

    bboxes = [f.bbox for f in result.findings]
    assert all(b is not None for b in bboxes)
    for x1, y1, x2, y2 in bboxes:
        assert 0.0 <= x1 < x2 <= info.width
        assert 0.0 <= y1 < y2 <= info.height

    # One detected box should overlap source, the other should overlap destination
    assert any(_bbox_overlaps(b, src_box) for b in bboxes if b is not None)
    assert any(_bbox_overlaps(b, dst_box) for b in bboxes if b is not None)


def test_clean_unmanipulated_image_reports_no_copy_move_findings() -> None:
    img = _make_textured_scene(width=640, height=480, seed=202)
    raw, info = _encode_image(img, fmt="PNG")

    result = SiftCopyMoveAnalyzer().analyze(raw, info)
    assert result.status == ModuleStatus.OK
    assert result.algorithm == "SIFT"
    assert result.findings == []
    assert result.message is not None and "kanıt" in result.message.lower()


def test_repetitive_pattern_rejected_by_ratio_and_geometry_filters() -> None:
    img = _make_repetitive_pattern_scene(width=640, height=480, tile_size=48)
    raw, info = _encode_image(img, fmt="PNG")

    result = SiftCopyMoveAnalyzer().analyze(raw, info)
    assert result.algorithm == "SIFT"
    assert result.status in (ModuleStatus.OK, ModuleStatus.UNCERTAIN)
    assert result.findings == []


def test_flat_low_texture_image_returns_uncertain() -> None:
    flat = Image.new("RGB", (400, 300), color=(128, 128, 128))
    raw, info = _encode_image(flat, fmt="PNG")

    result = SiftCopyMoveAnalyzer().analyze(raw, info)
    assert result.status == ModuleStatus.UNCERTAIN
    assert result.algorithm == "SIFT"
    assert result.findings == []
    assert result.keypoint_count is not None and result.keypoint_count < 25


def test_jpeg_png_and_animated_gif_first_frame_policy() -> None:
    # JPEG & PNG loading
    scene = _make_textured_scene(width=320, height=240, seed=55)
    for fmt in ("JPEG", "PNG"):
        raw, info = _encode_image(scene, fmt=fmt)
        loaded = load_image_for_forgery(raw, image_info=info)
        assert loaded.original_width == 320
        assert loaded.original_height == 240
        assert loaded.detected_format == fmt
        assert loaded.rgb.shape == (240, 320, 3)

    # Animated GIF: frame 0 is flat (uncertain), frame 1 is copy-move.
    # First-frame policy must analyze frame 0 ONLY.
    frame0 = Image.new("RGB", (320, 240), color=(90, 110, 130))
    frame1 = _make_copy_move_scene(
        width=320,
        height=240,
        src_box=(20, 20, 110, 110),
        dst_origin=(180, 110),
        seed=88,
    )
    buf = io.BytesIO()
    frame0.save(buf, format="GIF", save_all=True, append_images=[frame1], duration=100, loop=0)
    gif_bytes = buf.getvalue()
    gif_info = ImageInfo(
        format="GIF",
        width=320,
        height=240,
        file_size_bytes=len(gif_bytes),
        is_animated=True,
        frame_analyzed=0,
    )

    loaded_gif = load_image_for_forgery(gif_bytes, image_info=gif_info)
    assert loaded_gif.frame_analyzed == 0
    # Frame 0 is uniform gray-blue, so standard deviation is near 0
    assert float(np.std(loaded_gif.gray)) < 1.0

    gif_result = SiftCopyMoveAnalyzer().analyze(gif_bytes, gif_info)
    assert gif_result.status == ModuleStatus.UNCERTAIN
    assert gif_result.findings == []


def test_corrupt_and_empty_image_bytes_handled_safely() -> None:
    dummy_info = ImageInfo(format="JPEG", width=100, height=100)

    with pytest.raises(ImageLoadError):
        load_image_for_forgery(b"", image_info=dummy_info)

    with pytest.raises(ImageLoadError):
        load_image_for_forgery(b"not-a-valid-image-stream", image_info=dummy_info)

    result = SiftCopyMoveAnalyzer().analyze(b"corrupt-bytes", dummy_info)
    assert result.status == ModuleStatus.ERROR
    assert result.algorithm == "SIFT"
    assert result.findings == []
    assert result.error_detail is not None


def test_controlled_scaling_and_original_coordinate_mapping() -> None:
    # Build a 2400x1600 image (larger than default max_analysis_dim=1600)
    src_box = (180, 200, 620, 640)
    dst_origin = (1400, 760)
    dst_box = (dst_origin[0], dst_origin[1], dst_origin[0] + 440, dst_origin[1] + 440)
    img = _make_copy_move_scene(
        width=2400,
        height=1600,
        src_box=src_box,
        dst_origin=dst_origin,
        seed=303,
    )
    raw, info = _encode_image(img, fmt="JPEG", quality=92)

    loaded = load_image_for_forgery(raw, image_info=info, max_analysis_dim=1200)
    assert loaded.work_width == 1200
    assert loaded.work_height == 800
    assert loaded.scale_x == pytest.approx(0.5)
    assert loaded.scale_y == pytest.approx(0.5)

    mapped = map_bbox_to_original((100.0, 50.0, 300.0, 250.0), loaded)
    assert mapped == (200.0, 100.0, 600.0, 500.0)

    analyzer = SiftCopyMoveAnalyzer(SiftCopyMoveConfig(max_analysis_dim=1200))
    result = analyzer.analyze(raw, info)
    assert result.status == ModuleStatus.OK
    assert len(result.findings) == 2
    bboxes = [f.bbox for f in result.findings if f.bbox is not None]
    assert all(0.0 <= b[0] < b[2] <= 2400.0 and 0.0 <= b[1] < b[3] <= 1600.0 for b in bboxes)
    assert any(_bbox_overlaps(b, src_box) for b in bboxes)
    assert any(_bbox_overlaps(b, dst_box) for b in bboxes)


def test_deterministic_results_on_repeated_runs() -> None:
    img = _make_copy_move_scene(seed=77)
    raw, info = _encode_image(img, fmt="PNG")
    analyzer = SiftCopyMoveAnalyzer()

    r1 = analyzer.analyze(raw, info)
    r2 = analyzer.analyze(raw, info)
    assert r1.model_dump() == r2.model_dump()


def test_large_image_runtime_and_memory_within_limits() -> None:
    # ~12 MP image (4000x3000) to verify controlled downscaling stays well below 30s timeout
    img = _make_textured_scene(width=4000, height=3000, seed=404)
    raw, info = _encode_image(img, fmt="JPEG", quality=85)

    analyzer = SiftCopyMoveAnalyzer()
    tracemalloc.start()
    started = time.perf_counter()
    result = analyzer.analyze(raw, info)
    elapsed = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result.status == ModuleStatus.OK
    assert elapsed < 15.0, f"Large image took too long: {elapsed:.2f}s (module timeout is 30s)"
    assert peak_bytes < 512 * 1024 * 1024, f"Peak traced memory too high: {peak_bytes / (1024*1024):.1f} MB"


def test_phase1_does_not_break_k1_default_registry_mock_behavior_and_works_when_injected() -> None:
    # Default registry must still keep K2 in mock mode during Phase 1
    default_registry = ServiceRegistry.build()
    by_key = {d.key: d for d in default_registry.descriptors}
    assert by_key["classical"].mode == "mock"
    assert by_key["ai_models"].mode == "mock"

    # When explicitly injected into K1 AnalysisService, full AnalysisResponse validates cleanly
    img = _make_copy_move_scene(seed=505)
    raw, _ = _encode_image(img, fmt="PNG")
    service = AnalysisService(classical_analyzer=SiftCopyMoveAnalyzer())
    response = service.analyze(raw, filename="copy_move.png")
    assert response.classical.status == ModuleStatus.OK
    assert response.classical.algorithm == "SIFT"
    assert len(response.classical.findings) == 2
