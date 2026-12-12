"""K2 forgery detection package (US-02 classical, US-03 AI models).

Exports `create_classical_analyzer` and `create_ai_analyzers` for automatic
discovery by K1's `ServiceRegistry`. Heavy CV/ML libraries (`cv2`, `torch`,
`transformers`) remain lazily imported inside analysis/load paths so importing
this package does not trigger model loading or eager dependency failures.
"""

from .ai_detectors import create_ai_analyzers
from .classical_sift import create_classical_analyzer

__all__ = [
    "create_classical_analyzer",
    "create_ai_analyzers",
]
