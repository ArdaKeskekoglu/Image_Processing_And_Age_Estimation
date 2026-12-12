"""Phase 7 (P7-K2) reproducible offline demo runner for K2 forgery services (US-02 & US-03).

Usage:
    .venv\\Scripts\\python.exe scripts/k2_demo_runner.py

Design guarantees:
- Calls the real K2 services (`create_classical_analyzer`, `create_ai_analyzers`)
  injected into K1's `AnalysisService` — never fabricates mock/hardcoded outputs.
- Forces offline runtime (`HF_HUB_OFFLINE=1`, `local_files_only=True`) and never
  downloads model weights automatically.
- Uses deterministic, procedurally generated images (zero personal data) and
  explicitly distinguishes procedural graphics from real photographs / AI-generated
  images.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure repository root is importable when executed as `python scripts/k2_demo_runner.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Enforce strict offline mode (never auto-download weights during demo)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from PIL import Image, ImageDraw

from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.forgery.ai_detectors import (
    DEFAULT_CONVNEXT_SPEC,
    DEFAULT_VIT_NYUAD_SPEC,
    HuggingFaceAIForgeryAnalyzer,
    create_ai_analyzers,
)
from backend.forgery.classical_sift import create_classical_analyzer
from backend.schemas.analysis import ImageInfo


def _encode_png(img: Image.Image) -> tuple[bytes, ImageInfo]:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, ImageInfo(format="PNG", width=img.width, height=img.height, file_size_bytes=len(raw))


def _make_textured_scene(width: int = 720, height: int = 540, seed: int = 11) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for idx in range(38):
        cx = int(rng.integers(25, width - 25))
        cy = int(rng.integers(25, height - 25))
        r = int(rng.integers(8, 24))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        if idx % 2 == 0:
            draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(15, 15, 15))
        else:
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(240, 240, 240))
    return img


def _stamp_patch(img: Image.Image, box: tuple[int, int, int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = box
    h = y2 - y1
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


def _build_demo_images() -> dict[str, tuple[bytes, ImageInfo]]:
    # 1. Basic copy-move
    img_basic = _make_textured_scene(640, 480, seed=101)
    _stamp_patch(img_basic, (45, 55, 205, 215), seed=201)
    img_basic.paste(img_basic.crop((45, 55, 205, 215)), (390, 230))

    # 2. Rotated copy-move (30 degrees)
    img_rot = _make_textured_scene(720, 540, seed=102)
    _stamp_patch(img_rot, (40, 50, 220, 230), seed=202)
    rot_patch = img_rot.crop((40, 50, 220, 230)).convert("RGBA").rotate(30, expand=True, resample=Image.Resampling.BICUBIC)
    img_rot.paste(rot_patch, (410, 220), rot_patch)

    # 3. Scaled copy-move (1.25x)
    img_scale = _make_textured_scene(760, 560, seed=103)
    _stamp_patch(img_scale, (40, 40, 210, 210), seed=203)
    p_s = img_scale.crop((40, 40, 210, 210))
    scaled = p_s.resize((int(round(p_s.width * 1.25)), int(round(p_s.height * 1.25))), Image.Resampling.BICUBIC)
    img_scale.paste(scaled, (450, 260))

    # 4. Multi-region copy-move (2 independent pairs)
    img_multi = _make_textured_scene(840, 620, seed=104)
    _stamp_patch(img_multi, (30, 30, 190, 190), seed=204)
    _stamp_patch(img_multi, (40, 380, 200, 540), seed=205)
    img_multi.paste(img_multi.crop((30, 30, 190, 190)), (600, 40))
    img_multi.paste(img_multi.crop((40, 380, 200, 540)), (590, 390))

    # 5. Clean unmanipulated control
    img_clean = _make_textured_scene(640, 480, seed=105)

    # 6. Flat low-texture image -> uncertain
    img_flat = Image.new("RGB", (320, 240), color=(132, 132, 132))

    return {
        "sift_copy_move_basic": _encode_png(img_basic),
        "sift_copy_move_rotated_30deg": _encode_png(img_rot),
        "sift_copy_move_scaled_125pct": _encode_png(img_scale),
        "sift_copy_move_multi_region": _encode_png(img_multi),
        "sift_clean_control": _encode_png(img_clean),
        "sift_low_texture_uncertain": _encode_png(img_flat),
    }


def _summarize_ai(ai_results: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": m.name,
            "status": m.status.value,
            "score": m.score,
            "label": m.label,
            "threshold": m.threshold,
            "model_version": m.model_version,
            "error_detail": m.error_detail,
        }
        for m in ai_results
    ]


def run_k2_demo(
    *,
    cache_dir: str | None = None,
    include_optional_pilot_samples: bool = True,
) -> dict[str, Any]:
    """Execute all K2 Phase 7 demo scenarios offline and return structured real results."""
    started = time.perf_counter()
    classical = create_classical_analyzer()
    ai_analyzers = create_ai_analyzers(cache_dir=cache_dir)
    demo_images = _build_demo_images()

    scenarios: dict[str, Any] = {}

    # Classical US-02 scenarios (6 deterministic cases)
    for key, (raw, info) in demo_images.items():
        t0 = time.perf_counter()
        res = classical.analyze(raw, info)
        scenarios[key] = {
            "image_kind": "procedural_synthetic_scene",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "status": res.status.value,
            "algorithm": res.algorithm,
            "keypoint_count": res.keypoint_count,
            "match_count": res.match_count,
            "finding_count": len(res.findings),
            "bboxes": [list(f.bbox) for f in res.findings if f.bbox is not None],
        }

    # Scenario 7: Offline independent AI models on procedural graphic (clearly labeled)
    raw_clean, info_clean = demo_images["sift_clean_control"]
    t0 = time.perf_counter()
    ai_proc_results = [a.analyze(raw_clean, info_clean) for a in ai_analyzers]
    scenarios["ai_offline_independent_models"] = {
        "image_kind": "procedural_synthetic_graphic_not_generative_ai",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ai_models": _summarize_ai(ai_proc_results),
    }

    # Optional Scenario 7b: External MIT pilot labeled samples (if present outside repo)
    pilot_manifest = Path.home() / ".cache" / "k2_eval_dataset" / "manifest.json"
    if include_optional_pilot_samples and cache_dir is None and pilot_manifest.is_file():
        manifest = json.loads(pilot_manifest.read_text(encoding="utf-8"))
        test_recs = [r for r in manifest.get("records", []) if r.get("split") == "test"]
        first_real = next((r for r in test_recs if r.get("ground_truth") == "real"), None)
        first_ai = next((r for r in test_recs if r.get("ground_truth") == "ai"), None)
        pilot_outputs: list[dict[str, Any]] = []
        for rec in (first_real, first_ai):
            if rec is None:
                continue
            p = pilot_manifest.parent / "images" / rec["filename"]
            if not p.is_file():
                continue
            raw_p = p.read_bytes()
            info_p = ImageInfo(
                format=rec["format"],
                width=rec["width"],
                height=rec["height"],
                file_size_bytes=rec["size_bytes"],
            )
            pilot_outputs.append(
                {
                    "dataset": f"{manifest.get('dataset_id')}@{str(manifest.get('revision'))[:8]}",
                    "license": manifest.get("license"),
                    "row_idx": rec["row_idx"],
                    "ground_truth": rec["ground_truth"],
                    "ai_models": _summarize_ai([a.analyze(raw_p, info_p) for a in ai_analyzers]),
                }
            )
        if pilot_outputs:
            scenarios["ai_external_mit_pilot_samples"] = pilot_outputs

    # Scenario 8: Partial AI failure isolation inside K1 AnalysisService
    broken_cnn = HuggingFaceAIForgeryAnalyzer(
        DEFAULT_CONVNEXT_SPEC,
        loader=lambda _spec: (_ for _ in ()).throw(RuntimeError("simulated_demo_model_failure")),
    )
    vit_spec = (
        DEFAULT_VIT_NYUAD_SPEC
        if cache_dir is None
        else type(DEFAULT_VIT_NYUAD_SPEC)(**{**DEFAULT_VIT_NYUAD_SPEC.__dict__, "cache_dir": cache_dir})
    )
    service = AnalysisService(
        registry=ServiceRegistry.build(
            classical_analyzer=classical,
            ai_analyzers=(broken_cnn, HuggingFaceAIForgeryAnalyzer(vit_spec)),
        )
    )
    raw_cm, _ = demo_images["sift_copy_move_basic"]
    iso_resp = service.analyze(raw_cm, filename="demo_copy_move.png")
    scenarios["ai_partial_fault_isolation"] = {
        "metadata_status": iso_resp.metadata.status.value,
        "classical_status": iso_resp.classical.status.value,
        "classical_finding_count": len(iso_resp.classical.findings),
        "ai_models": _summarize_ai(iso_resp.ai_models),
    }

    # Scenario 9: Missing weights in an empty cache -> controlled UNAVAILABLE (no download)
    with tempfile.TemporaryDirectory() as empty_cache:
        missing_analyzers = create_ai_analyzers(cache_dir=empty_cache)
        missing_results = [a.analyze(raw_clean, info_clean) for a in missing_analyzers]
    scenarios["ai_missing_weights_graceful"] = {
        "ai_models": _summarize_ai(missing_results),
    }

    return {
        "offline_mode": os.environ.get("HF_HUB_OFFLINE", "1"),
        "total_elapsed_s": round(time.perf_counter() - started, 3),
        "disclaimer": (
            "Sonuçlar kesin gerçeklik veya sahtecilik kanıtı değildir; "
            "K2 izole servis çıktılarıdır."
        ),
        "scenarios": scenarios,
    }


def main() -> int:
    summary = run_k2_demo()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
