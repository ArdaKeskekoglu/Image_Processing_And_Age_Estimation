"""Phase 1 (P1-K2) SIFT-based classical copy-move forgery analysis prototype (US-02).

Scope & ethical boundaries:
- Targets intra-image copy-move duplication using SIFT keypoints, self-match
  exclusion, Lowe ratio filtering, and RANSAC geometric consistency.
- Not designed for splicing, retouching, or generative AI detection.
- Absence of classical findings is NEVER proof of image authenticity; results
  always disclose scope and uncertainty.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from backend.forgery.image_loader import (
    DEFAULT_MAX_ANALYSIS_DIM,
    ImageLoadError,
    LoadedImage,
    load_image_for_forgery,
    map_bbox_to_original,
)
from backend.schemas.analysis import (
    ClassicalFinding,
    ClassicalResult,
    ImageInfo,
    ModuleStatus,
)


@dataclass(frozen=True)
class SiftCopyMoveConfig:
    """Tunable parameters for SIFT copy-move analysis (adaptable after Phase 4 pilot)."""

    max_analysis_dim: int = DEFAULT_MAX_ANALYSIS_DIM
    max_features: int = 4000
    min_keypoints: int = 25
    knn_k: int = 4
    ratio_threshold: float = 0.75
    min_spatial_distance_ratio: float = 0.04
    min_spatial_distance_px: float = 16.0
    min_matches_for_geometry: int = 8
    ransac_reproj_threshold: float = 5.0
    min_inliers: int = 8
    min_inlier_ratio: float = 0.25
    min_region_span_px: float = 10.0
    bbox_padding_px: float = 6.0
    max_region_pairs: int = 3
    time_budget_seconds: float = 25.0


def _points_to_bbox(
    points: np.ndarray,
    loaded: LoadedImage,
    padding_px: float,
) -> tuple[float, float, float, float]:
    """Compute a padded working-space bounding box for a 2D point cluster."""
    xs = points[:, 0]
    ys = points[:, 1]
    wx1 = max(0.0, float(np.min(xs)) - padding_px)
    wy1 = max(0.0, float(np.min(ys)) - padding_px)
    wx2 = min(float(loaded.work_width), float(np.max(xs)) + padding_px)
    wy2 = min(float(loaded.work_height), float(np.max(ys)) + padding_px)
    if wx2 <= wx1:
        wx2 = min(float(loaded.work_width), wx1 + 1.0)
    if wy2 <= wy1:
        wy2 = min(float(loaded.work_height), wy1 + 1.0)
    return (wx1, wy1, wx2, wy2)


def _select_best_pair_for_keypoint(
    q_idx: int,
    keypoints: tuple,
    candidates: list,
    *,
    min_spatial_dist: float,
    ratio_threshold: float,
) -> tuple[tuple[int, int], float] | None:
    """Select one non-self, spatially separated, Lowe-ratio-verified match for keypoint q_idx."""
    qx, qy = keypoints[q_idx].pt
    valid: list[tuple[int, float]] = []
    for match in candidates:
        t_idx = match.trainIdx
        if t_idx == q_idx:
            continue
        tx, ty = keypoints[t_idx].pt
        if math.hypot(qx - tx, qy - ty) < min_spatial_dist:
            continue
        valid.append((t_idx, float(match.distance)))
        if len(valid) == 2:
            break

    if not valid:
        return None
    best_idx, best_dist = valid[0]
    if len(valid) == 2:
        second_dist = valid[1][1]
        if second_dist > 0.0 and best_dist >= ratio_threshold * second_dist:
            return None

    bx, by = keypoints[best_idx].pt
    pair = (q_idx, best_idx) if (qx, qy) <= (bx, by) else (best_idx, q_idx)
    return pair, best_dist


def _filter_non_self_matches(
    keypoints: tuple,
    knn_matches: list,
    *,
    min_spatial_dist: float,
    ratio_threshold: float,
) -> list[tuple[int, int, float]]:
    """Apply self-match exclusion, spatial separation, and Lowe ratio filtering.

    In regular repetitive natural textures (bricks, tiles, fences), multiple distant
    blocks share nearly identical descriptors so best_dist / second_dist approaches
    1.0 and is rejected by the ratio test.
    """
    dedup: dict[tuple[int, int], float] = {}
    for q_idx, candidates in enumerate(knn_matches):
        selected = _select_best_pair_for_keypoint(
            q_idx,
            keypoints,
            candidates,
            min_spatial_dist=min_spatial_dist,
            ratio_threshold=ratio_threshold,
        )
        if selected is None:
            continue
        pair, best_dist = selected
        prev = dedup.get(pair)
        if prev is None or best_dist < prev:
            dedup[pair] = best_dist

    return [(a, b, dist) for (a, b), dist in sorted(dedup.items())]


def _build_pair_findings(
    *,
    pair_index: int,
    inlier_count: int,
    inlier_ratio: float,
    src_work_bbox: tuple[float, float, float, float],
    dst_work_bbox: tuple[float, float, float, float],
    loaded: LoadedImage,
    max_region_pairs: int,
    is_mirrored: bool = False,
) -> list[ClassicalFinding]:
    """Convert one verified working-space copy-move pair into two ClassicalFinding items."""
    src_orig_bbox = map_bbox_to_original(src_work_bbox, loaded)
    dst_orig_bbox = map_bbox_to_original(dst_work_bbox, loaded)
    confidence = round(
        min(0.95, 0.40 + 0.40 * inlier_ratio + 0.005 * min(inlier_count, 30)),
        2,
    )
    pair_label = f"Çift #{pair_index}" if max_region_pairs > 1 else "Çift"
    kind = "aynalanmış copy-paste (kopyala-yapıştır)" if is_mirrored else "copy-paste (kopyala-yapıştır)"
    return [
        ClassicalFinding(
            description=(
                f"SIFT geometrik tutarlı {kind} bölge {pair_label}-A "
                f"({inlier_count} RANSAC inlier eşleşmesi; tekrarlayan doğal "
                "dokularla karışabilir, kesin sahtecilik kanıtı değildir)."
            ),
            bbox=src_orig_bbox,
            match_count=inlier_count,
            confidence=confidence,
        ),
        ClassicalFinding(
            description=(
                f"SIFT geometrik tutarlı {kind} bölge {pair_label}-B "
                f"({inlier_count} RANSAC inlier eşleşmesi; "
                f"{pair_label}-A ile eşleşen olası kopya alan)."
            ),
            bbox=dst_orig_bbox,
            match_count=inlier_count,
            confidence=confidence,
        ),
    ]


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _is_valid_mirror_affine(matrix: np.ndarray) -> bool:
    """Validate that a 2x3 affine transform is a well-conditioned mirror reflection (det < 0)."""
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    if float(np.linalg.det(linear)) >= 0.0:
        return False
    singular_vals = np.linalg.svd(linear, compute_uv=False)
    s_max, s_min = float(singular_vals[0]), float(singular_vals[1])
    if s_min < 0.40 or s_max > 2.50:
        return False
    return (s_max / s_min) <= 1.35


def _filter_mirror_matches(
    keypoints: tuple,
    flipped_keypoints: tuple,
    knn_matches: list,
    *,
    work_width: int,
    min_spatial_dist: float,
    ratio_threshold: float,
) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Filter Lowe-ratio-verified mirror matches and deduplicate symmetric A<->B pairs."""
    dedup: dict[tuple[int, int, int, int], tuple[tuple[float, float], tuple[float, float], float]] = {}
    for q_idx, candidates in enumerate(knn_matches):
        if len(candidates) < 2:
            continue
        best, second = candidates[0], candidates[1]
        if second.distance <= 0.0 or best.distance >= ratio_threshold * second.distance:
            continue

        qx, qy = keypoints[q_idx].pt
        fx, fy = flipped_keypoints[best.trainIdx].pt
        tx = (float(work_width) - 1.0) - float(fx)
        ty = float(fy)
        if math.hypot(qx - tx, qy - ty) < min_spatial_dist:
            continue

        p_left, p_right = ((float(qx), float(qy)), (tx, ty)) if (qx, qy) <= (tx, ty) else ((tx, ty), (float(qx), float(qy)))
        key = (
            round(p_left[0] / 3.0),
            round(p_left[1] / 3.0),
            round(p_right[0] / 3.0),
            round(p_right[1] / 3.0),
        )
        dist = float(best.distance)
        prev = dedup.get(key)
        if prev is None or dist < prev[2]:
            dedup[key] = (p_left, p_right, dist)

    return [dedup[k] for k in sorted(dedup.keys())]


def _extract_mirror_findings(
    *,
    cv2_mod,
    sift_detector,
    keypoints: tuple,
    descriptors: np.ndarray,
    loaded: LoadedImage,
    min_spatial_dist: float,
    cfg: SiftCopyMoveConfig,
    started: float,
    max_pairs_remaining: int,
    start_pair_index: int,
) -> tuple[list[ClassicalFinding], int, int, bool]:
    """Detect horizontally/vertically mirrored copy-move regions via flipped-image SIFT + RANSAC."""
    if max_pairs_remaining <= 0:
        return [], 0, 0, False
    if (time.perf_counter() - started) > cfg.time_budget_seconds:
        return [], 0, 0, True

    flipped_gray = cv2_mod.flip(loaded.gray, 1)
    flipped_kps, flipped_desc = sift_detector.detectAndCompute(flipped_gray, None)
    if flipped_kps is None or flipped_desc is None or len(flipped_desc) < 2:
        return [], 0, 0, False

    knn_mirror = cv2_mod.BFMatcher(cv2_mod.NORM_L2, crossCheck=False).knnMatch(
        descriptors, flipped_desc, k=2
    )
    remaining_pairs = _filter_mirror_matches(
        keypoints,
        flipped_kps,
        knn_mirror,
        work_width=loaded.work_width,
        min_spatial_dist=min_spatial_dist,
        ratio_threshold=cfg.ratio_threshold,
    )

    findings: list[ClassicalFinding] = []
    total_inliers = 0
    found_pairs = 0

    while (
        found_pairs < max_pairs_remaining
        and len(remaining_pairs) >= cfg.min_matches_for_geometry
    ):
        if (time.perf_counter() - started) > cfg.time_budget_seconds:
            return findings, found_pairs, total_inliers, not findings

        src_pts = np.array([p[0] for p in remaining_pairs], dtype=np.float32)
        dst_pts = np.array([p[1] for p in remaining_pairs], dtype=np.float32)
        matrix, inlier_mask = cv2_mod.estimateAffine2D(
            src_pts,
            dst_pts,
            method=cv2_mod.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_threshold,
            maxIters=2000,
            confidence=0.99,
        )
        if matrix is None or inlier_mask is None:
            break

        inliers = inlier_mask.ravel().astype(bool)
        inlier_count = int(np.sum(inliers))
        inlier_ratio = inlier_count / float(len(remaining_pairs))
        if inlier_count < cfg.min_inliers or inlier_ratio < cfg.min_inlier_ratio:
            break

        inlier_src = src_pts[inliers]
        inlier_dst = dst_pts[inliers]
        remaining_pairs = [
            pair for pair, is_inlier in zip(remaining_pairs, inliers) if not is_inlier
        ]

        if not _is_valid_mirror_affine(matrix):
            continue

        centroid_dist = float(math.hypot(*(np.mean(inlier_src, axis=0) - np.mean(inlier_dst, axis=0))))
        src_work_bbox = _points_to_bbox(inlier_src, loaded, cfg.bbox_padding_px)
        dst_work_bbox = _points_to_bbox(inlier_dst, loaded, cfg.bbox_padding_px)
        src_span = max(src_work_bbox[2] - src_work_bbox[0], src_work_bbox[3] - src_work_bbox[1])
        dst_span = max(dst_work_bbox[2] - dst_work_bbox[0], dst_work_bbox[3] - dst_work_bbox[1])
        if (
            centroid_dist < min_spatial_dist
            or src_span < cfg.min_region_span_px
            or dst_span < cfg.min_region_span_px
            or _bbox_iou(src_work_bbox, dst_work_bbox) >= 0.50
        ):
            continue

        found_pairs += 1
        total_inliers += inlier_count
        findings.extend(
            _build_pair_findings(
                pair_index=start_pair_index + found_pairs,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                src_work_bbox=src_work_bbox,
                dst_work_bbox=dst_work_bbox,
                loaded=loaded,
                max_region_pairs=cfg.max_region_pairs,
                is_mirrored=True,
            )
        )

    return findings, found_pairs, total_inliers, False


def _extract_geometric_findings(
    *,
    cv2_mod,
    keypoints: tuple,
    filtered_pairs: list[tuple[int, int, float]],
    loaded: LoadedImage,
    min_spatial_dist: float,
    cfg: SiftCopyMoveConfig,
    started: float,
) -> tuple[list[ClassicalFinding], int, int, bool]:
    """Run iterative affine RANSAC to extract up to max_region_pairs copy-move findings.

    Returns (findings, pair_count, total_inliers, timed_out_without_findings).
    """
    remaining_pairs = list(filtered_pairs)
    findings: list[ClassicalFinding] = []
    total_inliers = 0
    pair_index = 0

    while (
        pair_index < cfg.max_region_pairs
        and len(remaining_pairs) >= cfg.min_matches_for_geometry
    ):
        if (time.perf_counter() - started) > cfg.time_budget_seconds:
            return findings, pair_index, total_inliers, not findings

        src_pts = np.array([keypoints[a].pt for a, _, _ in remaining_pairs], dtype=np.float32)
        dst_pts = np.array([keypoints[b].pt for _, b, _ in remaining_pairs], dtype=np.float32)
        matrix, inlier_mask = cv2_mod.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2_mod.RANSAC,
            ransacReprojThreshold=cfg.ransac_reproj_threshold,
            maxIters=2000,
            confidence=0.99,
        )
        if matrix is None or inlier_mask is None:
            break

        inliers = inlier_mask.ravel().astype(bool)
        inlier_count = int(np.sum(inliers))
        inlier_ratio = inlier_count / float(len(remaining_pairs))
        if inlier_count < cfg.min_inliers or inlier_ratio < cfg.min_inlier_ratio:
            break

        inlier_src = src_pts[inliers]
        inlier_dst = dst_pts[inliers]
        remaining_pairs = [
            pair for pair, is_inlier in zip(remaining_pairs, inliers) if not is_inlier
        ]

        centroid_dist = float(math.hypot(*(np.mean(inlier_src, axis=0) - np.mean(inlier_dst, axis=0))))
        src_work_bbox = _points_to_bbox(inlier_src, loaded, cfg.bbox_padding_px)
        dst_work_bbox = _points_to_bbox(inlier_dst, loaded, cfg.bbox_padding_px)
        src_span = max(src_work_bbox[2] - src_work_bbox[0], src_work_bbox[3] - src_work_bbox[1])
        dst_span = max(dst_work_bbox[2] - dst_work_bbox[0], dst_work_bbox[3] - dst_work_bbox[1])
        if (
            centroid_dist < min_spatial_dist
            or src_span < cfg.min_region_span_px
            or dst_span < cfg.min_region_span_px
        ):
            continue

        pair_index += 1
        total_inliers += inlier_count
        findings.extend(
            _build_pair_findings(
                pair_index=pair_index,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
                src_work_bbox=src_work_bbox,
                dst_work_bbox=dst_work_bbox,
                loaded=loaded,
                max_region_pairs=cfg.max_region_pairs,
            )
        )

    return findings, pair_index, total_inliers, False


class SiftCopyMoveAnalyzer:
    """SIFT-based classical copy-move analyzer implementing ClassicalForgeryAnalyzer."""

    algorithm_name: str = "SIFT"

    def __init__(self, config: SiftCopyMoveConfig | None = None) -> None:
        self.config = config or SiftCopyMoveConfig()

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> ClassicalResult:
        """Analyze raw image bytes for geometrically consistent copy-move duplication."""
        started = time.perf_counter()
        cfg = self.config

        try:
            loaded = load_image_for_forgery(
                image_bytes,
                image_info=image_info,
                max_analysis_dim=cfg.max_analysis_dim,
            )
        except ImageLoadError as exc:
            return ClassicalResult(
                status=ModuleStatus.ERROR,
                findings=[],
                algorithm=self.algorithm_name,
                keypoint_count=None,
                match_count=None,
                message="Görüntü klasik sahtecilik analizi için okunamadı.",
                error_detail=str(exc),
            )

        try:
            import cv2  # Lazy import so missing cv2 never breaks package import
        except Exception as exc:  # pragma: no cover - defensive fallback
            return ClassicalResult(
                status=ModuleStatus.ERROR,
                findings=[],
                algorithm=self.algorithm_name,
                message="OpenCV (cv2) yüklenemediği için SIFT analizi çalıştırılamadı.",
                error_detail=f"{type(exc).__name__}: {exc}",
            )

        sift_detector = cv2.SIFT_create(nfeatures=cfg.max_features)
        keypoints, descriptors = sift_detector.detectAndCompute(loaded.gray, None)
        kp_count = len(keypoints) if keypoints is not None else 0

        if kp_count < cfg.min_keypoints or descriptors is None or len(descriptors) < cfg.min_keypoints:
            return ClassicalResult(
                status=ModuleStatus.UNCERTAIN,
                findings=[],
                algorithm=self.algorithm_name,
                keypoint_count=kp_count,
                match_count=0,
                message=(
                    f"Yetersiz özellik noktası ({kp_count} < {cfg.min_keypoints}). "
                    "Görüntü çok düz, bulanık veya düşük dokulu olduğundan klasik "
                    "copy-paste (kopyala-yapıştır) analizi belirsiz sonuç verdi."
                ),
            )

        if (time.perf_counter() - started) > cfg.time_budget_seconds:
            return ClassicalResult(
                status=ModuleStatus.UNCERTAIN,
                findings=[],
                algorithm=self.algorithm_name,
                keypoint_count=kp_count,
                match_count=0,
                message="Klasik SIFT analizi zaman bütçesine ulaştı; sonuç belirsiz bırakıldı.",
            )

        knn_matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False).knnMatch(
            descriptors, descriptors, k=min(cfg.knn_k, kp_count)
        )
        min_spatial_dist = max(
            cfg.min_spatial_distance_px,
            min(loaded.work_width, loaded.work_height) * cfg.min_spatial_distance_ratio,
        )
        filtered_pairs = _filter_non_self_matches(
            keypoints,
            knn_matches,
            min_spatial_dist=min_spatial_dist,
            ratio_threshold=cfg.ratio_threshold,
        )
        candidate_match_count = len(filtered_pairs)

        findings: list[ClassicalFinding] = []
        std_pairs = 0
        std_inliers = 0
        if candidate_match_count >= cfg.min_matches_for_geometry:
            findings, std_pairs, std_inliers, timed_out = _extract_geometric_findings(
                cv2_mod=cv2,
                keypoints=keypoints,
                filtered_pairs=filtered_pairs,
                loaded=loaded,
                min_spatial_dist=min_spatial_dist,
                cfg=cfg,
                started=started,
            )
            if timed_out:
                return ClassicalResult(
                    status=ModuleStatus.UNCERTAIN,
                    findings=[],
                    algorithm=self.algorithm_name,
                    keypoint_count=kp_count,
                    match_count=candidate_match_count,
                    message="Klasik SIFT analizi geometrik doğrulama sırasında zaman bütçesine ulaştı.",
                )

        mirror_findings, mirror_pairs, mirror_inliers, mirror_timed_out = _extract_mirror_findings(
            cv2_mod=cv2,
            sift_detector=sift_detector,
            keypoints=keypoints,
            descriptors=descriptors,
            loaded=loaded,
            min_spatial_dist=min_spatial_dist,
            cfg=cfg,
            started=started,
            max_pairs_remaining=cfg.max_region_pairs - std_pairs,
            start_pair_index=std_pairs,
        )
        if mirror_timed_out and not findings:
            return ClassicalResult(
                status=ModuleStatus.UNCERTAIN,
                findings=[],
                algorithm=self.algorithm_name,
                keypoint_count=kp_count,
                match_count=candidate_match_count,
                message="Klasik SIFT analizi aynalanmış bölge doğrulaması sırasında zaman bütçesine ulaştı.",
            )

        all_findings = findings + mirror_findings
        total_pairs = std_pairs + mirror_pairs
        total_inliers = std_inliers + mirror_inliers

        if not all_findings:
            return ClassicalResult(
                status=ModuleStatus.OK,
                findings=[],
                algorithm=self.algorithm_name,
                keypoint_count=kp_count,
                match_count=candidate_match_count,
                message=(
                    "Geometrik olarak tutarlı copy-paste (kopyala-yapıştır) bulgusu tespit "
                    "edilmedi. Bu sonuç görüntünün kesin olarak gerçek olduğu kanıtı değildir."
                ),
            )

        if mirror_pairs > 0 and std_pairs == 0:
            summary_prefix = (
                f"Aynalanmış copy-paste (kopyala-yapıştır) belirtisi tespit edildi: "
                f"SIFT analizi {total_pairs} adet geometrik olarak tutarlı aynalanmış kopya bölge çifti saptadı "
            )
        else:
            summary_prefix = (
                f"Copy-paste (kopyala-yapıştır) belirtisi tespit edildi: "
                f"SIFT analizi {total_pairs} adet geometrik olarak tutarlı kopyala-yapıştır bölge çifti saptadı "
            )

        return ClassicalResult(
            status=ModuleStatus.OK,
            findings=all_findings,
            algorithm=self.algorithm_name,
            keypoint_count=kp_count,
            match_count=total_inliers,
            message=(
                f"{summary_prefix}(toplam {total_inliers} RANSAC inlier eşleşmesi). "
                "Sonuç kesin sahtecilik kanıtı değildir; görsel inceleme önerilir."
            ),
        )


def create_classical_analyzer(
    config: SiftCopyMoveConfig | None = None,
) -> SiftCopyMoveAnalyzer:
    """Factory creating the K2 SIFT classical forgery analyzer (US-02).

    Note: Kept in classical_sift.py during Phase 2 and intentionally not yet
    re-exported from backend.forgery.__init__ until K1 mock-fallback tests are
    coordinated across the team.
    """
    return SiftCopyMoveAnalyzer(config=config)
