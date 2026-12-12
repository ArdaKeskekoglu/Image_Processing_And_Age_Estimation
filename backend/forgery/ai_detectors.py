"""Phase 3 (P3-K2) independent AI forgery analyzers (US-03: 1 CNN + 1 ViT).

Design & safety guarantees:
- Two architecturally independent models (ConvNeXt CNN + ViT Transformer),
  each producing its own AIModelResult; scores are NEVER merged.
- Offline-only runtime loading (`local_files_only=True`, `trust_remote_code=False`)
  from external cache; no weights stored in the repository and no user images
  are ever sent to external services.
- Thread-safe single-load caching (`threading.Lock`) with `model.eval()` and
  `torch.inference_mode()` on CPU by default.
- Missing weights return `ModuleStatus.UNAVAILABLE` (`score=None, label=None`);
  corrupt weights or runtime errors return `ModuleStatus.ERROR` (`score=None, label=None`)
  without affecting the other AI model, SIFT, K1, or K3.
- Thresholds (0.35 / 0.65) are explicitly documented as provisional Phase 3
  placeholders pending Phase 4 controlled calibration.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image

from backend.forgery.image_loader import ImageLoadError, load_image_for_forgery
from backend.schemas.analysis import AIModelResult, ImageInfo, ModuleStatus

ScoreMode = Literal["positive_label", "complement_of_label"]
ProcessorKind = Literal["convnext_pil", "vit_pil"]

CONVNEXT_REPO_ID = "mmanikanta/ConvNeXT_AI_image_detector"
CONVNEXT_REVISION = "bb63f4c062bd572ed50dcc2a28f1d67e8b8d8511"

VIT_NYUAD_REPO_ID = "NYUAD-ComNets/NYUAD_AI-generated_images_detector"
VIT_NYUAD_REVISION = "b0a2e665f6e40164436cae6c0c95e7e4386f7684"


@dataclass(frozen=True)
class AIModelSpec:
    """Declarative specification for one independent Hugging Face AI forgery detector."""

    model_name: str
    repo_id: str
    revision: str
    architecture: str
    model_version: str
    processor_kind: ProcessorKind
    score_mode: ScoreMode
    target_label: str
    score_meaning: str
    provisional_low_threshold: float = 0.35
    provisional_high_threshold: float = 0.65
    cache_dir: str | None = None


DEFAULT_CONVNEXT_SPEC = AIModelSpec(
    model_name="convnext_ai_detector",
    repo_id=CONVNEXT_REPO_ID,
    revision=CONVNEXT_REVISION,
    architecture="ConvNextForImageClassification (CNN)",
    model_version=f"convnext-tiny@{CONVNEXT_REVISION[:8]}",
    processor_kind="convnext_pil",
    score_mode="positive_label",
    target_label="FAKE",
    score_meaning=(
        "CNN (ConvNeXt-Tiny) modelinin FAKE sınıfı olasılık sinyali (0.0–1.0). "
        "AI-üretimi görsel tespiti kapsamındadır; eğitim veri seti model kartında "
        "belirtilmemiştir. Eşik (0.35/0.65) Faz 4 kalibrasyonu bekleyen geçici "
        "değerdir; kesin gerçeklik veya sahtecilik kanıtı değildir."
    ),
)

DEFAULT_VIT_NYUAD_SPEC = AIModelSpec(
    model_name="vit_nyuad_ai_detector",
    repo_id=VIT_NYUAD_REPO_ID,
    revision=VIT_NYUAD_REVISION,
    architecture="ViTForImageClassification (Vision Transformer)",
    model_version=f"nyuad-vit@{VIT_NYUAD_REVISION[:8]}",
    processor_kind="vit_pil",
    score_mode="complement_of_label",
    target_label="real",
    score_meaning=(
        "Vision Transformer (NYUAD, AlDahoul & Zaki 2024) modelinin 1 - P(real) "
        "= P(dalle) + P(sd) sentetiklik sinyali (0.0–1.0). DALL-E/Stable Diffusion "
        "kapsamındadır; klasik copy-move/splicing için tasarlanmamıştır. Eşik "
        "(0.35/0.65) Faz 4 kalibrasyonu bekleyen geçici değerdir; kesin kanıt değildir."
    ),
)


def _is_missing_cache_error(exc: BaseException) -> bool:
    """Classify local cache / missing weight exceptions as UNAVAILABLE vs ERROR."""
    if isinstance(exc, FileNotFoundError):
        return True
    name = type(exc).__name__
    if name in {"LocalEntryNotFoundError", "EntryNotFoundError", "RepositoryNotFoundError"}:
        return True
    msg = str(exc).lower()
    return (
        "local_files_only" in msg
        or "cannot find the requested files in the local cache" in msg
        or "no such file or directory" in msg
        or "does not appear to have a file named" in msg
        or "correct path to a directory containing" in msg
        or "is not a local folder and is not a valid model identifier" in msg
    )


def _resolve_label_index(id2label: dict[Any, str], target_label: str) -> int:
    """Find class index in model.config.id2label (case-insensitive) without guessing."""
    wanted = target_label.strip().lower()
    for raw_idx, label in id2label.items():
        if str(label).strip().lower() == wanted:
            return int(raw_idx)
    raise ValueError(
        f"Expected label '{target_label}' not found in model id2label={id2label}"
    )


def _load_hf_artifacts(
    spec: AIModelSpec,
) -> tuple[Any, Any]:
    """Load processor and model strictly offline with trust_remote_code=False."""
    from transformers import (
        AutoModelForImageClassification,
        ConvNextImageProcessorPil,
        ViTImageProcessorPil,
    )

    kwargs: dict[str, Any] = {
        "revision": spec.revision,
        "local_files_only": True,
        "trust_remote_code": False,
    }
    cache_dir = spec.cache_dir or os.getenv("K2_MODEL_CACHE_DIR") or None
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    if spec.processor_kind == "convnext_pil":
        processor = ConvNextImageProcessorPil.from_pretrained(spec.repo_id, **kwargs)
    elif spec.processor_kind == "vit_pil":
        processor = ViTImageProcessorPil.from_pretrained(spec.repo_id, **kwargs)
    else:
        raise ValueError(f"Unsupported processor_kind: {spec.processor_kind}")

    model = AutoModelForImageClassification.from_pretrained(spec.repo_id, **kwargs)
    model.eval()
    return processor, model


def _compute_synthetic_score(
    probabilities: list[float],
    id2label: dict[Any, str],
    spec: AIModelSpec,
) -> float:
    """Map model softmax probabilities to normalized [0.0, 1.0] synthetic signal score."""
    idx = _resolve_label_index(id2label, spec.target_label)
    if idx < 0 or idx >= len(probabilities):
        raise ValueError(
            f"Label index {idx} out of range for {len(probabilities)} logits."
        )
    prob = float(probabilities[idx])
    raw_score = prob if spec.score_mode == "positive_label" else (1.0 - prob)
    return round(max(0.0, min(1.0, raw_score)), 4)


def _classify_score(
    score: float,
    spec: AIModelSpec,
) -> tuple[ModuleStatus, str]:
    """Assign provisional non-absolute label and status (never absolute proof)."""
    if score < spec.provisional_low_threshold:
        return ModuleStatus.OK, "low_synthetic_signal"
    if score > spec.provisional_high_threshold:
        return ModuleStatus.OK, "elevated_synthetic_signal"
    return ModuleStatus.UNCERTAIN, "uncertain_signal"


class HuggingFaceAIForgeryAnalyzer:
    """Thread-safe offline AI forgery analyzer implementing AIForgeryAnalyzer."""

    def __init__(
        self,
        spec: AIModelSpec,
        *,
        loader=_load_hf_artifacts,
    ) -> None:
        self.spec = spec
        self.model_name = spec.model_name
        self._loader = loader
        self._lock = threading.Lock()
        self._processor: Any | None = None
        self._model: Any | None = None
        self._load_count: int = 0
        self._cached_status: ModuleStatus | None = None
        self._cached_error_detail: str | None = None

    @property
    def load_count(self) -> int:
        """Number of times underlying model loading was attempted (for concurrency tests)."""
        return self._load_count

    def _ensure_loaded(self) -> tuple[Any | None, Any | None, ModuleStatus | None, str | None]:
        """Thread-safe single-load initializer; caches loaded model or terminal load failure."""
        if self._model is not None and self._processor is not None:
            return self._processor, self._model, None, None
        if self._cached_status is not None:
            return None, None, self._cached_status, self._cached_error_detail

        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._processor, self._model, None, None
            if self._cached_status is not None:
                return None, None, self._cached_status, self._cached_error_detail

            self._load_count += 1
            try:
                processor, model = self._loader(self.spec)
                # Validate expected class label exists in actual config.json
                id2label = getattr(getattr(model, "config", None), "id2label", None)
                if not isinstance(id2label, dict) or not id2label:
                    raise ValueError("Loaded model config is missing id2label mapping.")
                _resolve_label_index(id2label, self.spec.target_label)
                self._processor = processor
                self._model = model
                return processor, model, None, None
            except Exception as exc:
                if _is_missing_cache_error(exc):
                    self._cached_status = ModuleStatus.UNAVAILABLE
                    self._cached_error_detail = (
                        f"model_weights_not_found_locally:{self.spec.repo_id}@{self.spec.revision[:8]}"
                    )
                else:
                    self._cached_status = ModuleStatus.ERROR
                    self._cached_error_detail = f"model_load_error:{type(exc).__name__}"
                return None, None, self._cached_status, self._cached_error_detail

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> AIModelResult:
        """Run isolated offline CPU inference for one independent AI forgery model."""
        processor, model, fail_status, fail_detail = self._ensure_loaded()
        if fail_status is not None or processor is None or model is None:
            return AIModelResult(
                name=self.model_name,
                status=fail_status or ModuleStatus.ERROR,
                score=None,
                label=None,
                score_meaning=self.spec.score_meaning,
                threshold=self.spec.provisional_high_threshold,
                model_version=self.spec.model_version,
                error_detail=fail_detail or "model_not_initialized",
            )

        try:
            loaded = load_image_for_forgery(
                image_bytes,
                image_info=image_info,
                max_analysis_dim=1600,
            )
            pil_rgb = Image.fromarray(loaded.rgb, mode="RGB")
        except ImageLoadError as exc:
            return AIModelResult(
                name=self.model_name,
                status=ModuleStatus.ERROR,
                score=None,
                label=None,
                score_meaning=self.spec.score_meaning,
                threshold=self.spec.provisional_high_threshold,
                model_version=self.spec.model_version,
                error_detail=f"image_decode_error:{type(exc).__name__}",
            )

        try:
            import torch

            with torch.inference_mode():
                inputs = processor(images=pil_rgb, return_tensors="pt")
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().tolist()

            score = _compute_synthetic_score(probs, model.config.id2label, self.spec)
            status, label = _classify_score(score, self.spec)
            return AIModelResult(
                name=self.model_name,
                status=status,
                score=score,
                label=label,
                score_meaning=self.spec.score_meaning,
                threshold=self.spec.provisional_high_threshold,
                model_version=self.spec.model_version,
                error_detail=None,
            )
        except Exception as exc:
            return AIModelResult(
                name=self.model_name,
                status=ModuleStatus.ERROR,
                score=None,
                label=None,
                score_meaning=self.spec.score_meaning,
                threshold=self.spec.provisional_high_threshold,
                model_version=self.spec.model_version,
                error_detail=f"inference_error:{type(exc).__name__}",
            )


def create_ai_analyzers(
    *,
    cache_dir: str | None = None,
    preload: bool = False,
) -> tuple[HuggingFaceAIForgeryAnalyzer, ...]:
    """Factory returning the two independent K2 AI forgery analyzers (CNN + ViT).

    Note: Kept in ai_detectors.py during Phase 3 and intentionally NOT yet
    re-exported from backend.forgery.__init__ until K1 mock-fallback tests are
    coordinated across the team.
    """
    specs = (
        AIModelSpec(**{**DEFAULT_CONVNEXT_SPEC.__dict__, "cache_dir": cache_dir}),
        AIModelSpec(**{**DEFAULT_VIT_NYUAD_SPEC.__dict__, "cache_dir": cache_dir}),
    )
    analyzers = tuple(HuggingFaceAIForgeryAnalyzer(spec) for spec in specs)
    if preload:
        for analyzer in analyzers:
            analyzer._ensure_loaded()
    return analyzers
