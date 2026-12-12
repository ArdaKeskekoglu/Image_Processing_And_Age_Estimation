"""K2 forgery detection package (US-02 classical, US-03 AI models).

Phase 1 (P1-K2) note:
- `create_classical_analyzer` and `create_ai_analyzers` are intentionally NOT
  exported yet so K1's default ServiceRegistry mock fallback behavior and
  baseline regression tests remain unaffected during Phase 1 prototyping.
- Heavy optional ML/CV dependencies are never imported at package top level.
"""
