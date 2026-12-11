"""Read-only release hygiene, packaging, and dependency verifier for K1 delivery (P7-K1).

Usage:
    python scripts/verify_release.py
"""

from __future__ import annotations

import importlib.metadata as md
import sys
from dataclasses import dataclass
from pathlib import Path

REQUIRED_K1_FILES: tuple[str, ...] = (
    "backend/schemas/analysis.py",
    "backend/schemas/interfaces.py",
    "backend/app/config.py",
    "backend/app/validators.py",
    "backend/app/metadata.py",
    "backend/app/mocks.py",
    "backend/app/registry.py",
    "backend/app/services.py",
    "backend/app/main.py",
    "frontend/index.html",
    "frontend/styles.css",
    "frontend/app.js",
    "requirements.txt",
    "pyproject.toml",
    ".env.example",
    "sonar-project.properties",
    "docs/k1-phase0-wireframe.md",
    "docs/k1-wireframe.html",
    "docs/k1-phase0-proposals.md",
    "docs/k1-phase5-std-report.md",
    "docs/k1-setup-and-quality.md",
    "docs/k1-phase7-architecture.md",
    "docs/k1-phase7-licenses.md",
    "docs/k1-phase7-delivery-pack.md",
    "docs/progress/K1.md",
)

FORBIDDEN_WEIGHT_SUFFIXES: frozenset[str] = frozenset(
    {".pt", ".pth", ".onnx", ".h5", ".safetensors", ".ckpt"}
)

FORBIDDEN_PATHS: tuple[str, ...] = (
    ".env",
    "uploads",
    "outputs",
    "data/private",
)

IGNORED_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", "htmlcov"})


@dataclass(frozen=True)
class ReleaseReport:
    missing_files: tuple[str, ...]
    forbidden_findings: tuple[str, ...]
    missing_packages: tuple[str, ...]
    app_import_error: str | None

    @property
    def ok(self) -> bool:
        return not (
            self.missing_files
            or self.forbidden_findings
            or self.missing_packages
            or self.app_import_error
        )


def parse_requirement_names(req_path: Path) -> list[str]:
    names: list[str] = []
    if not req_path.is_file():
        return names
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg = line.split("==")[0].split(">=")[0].split("<=")[0].split("[")[0].strip()
        if pkg:
            names.append(pkg)
    return names


def scan_forbidden_artifacts(repo_root: Path) -> list[str]:
    findings: list[str] = []
    for rel in FORBIDDEN_PATHS:
        target = repo_root / rel
        if target.exists():
            findings.append(f"forbidden_path:{rel}")

    for path in repo_root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
            rel = path.relative_to(repo_root).as_posix()
            findings.append(f"model_weight:{rel}")
    return sorted(findings)


def verify_repository(repo_root: Path, *, check_runtime_app: bool = True) -> ReleaseReport:
    missing_files = tuple(
        rel for rel in REQUIRED_K1_FILES if not (repo_root / rel).is_file()
    )
    forbidden_findings = tuple(scan_forbidden_artifacts(repo_root))

    missing_packages: list[str] = []
    for pkg in parse_requirement_names(repo_root / "requirements.txt"):
        try:
            md.version(pkg)
        except md.PackageNotFoundError:
            missing_packages.append(pkg)

    app_error: str | None = None
    if check_runtime_app:
        root_str = str(repo_root.resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            from backend.app.main import create_app

            app = create_app()
            if not getattr(app, "routes", None):
                app_error = "FastAPI app has no registered routes"
        except Exception as exc:
            app_error = f"{type(exc).__name__}: {exc}"

    return ReleaseReport(
        missing_files=missing_files,
        forbidden_findings=forbidden_findings,
        missing_packages=tuple(missing_packages),
        app_import_error=app_error,
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    report = verify_repository(repo_root)
    print(f"Release check root: {repo_root}")
    print(f"Missing required files : {len(report.missing_files)}")
    print(f"Forbidden artifacts    : {len(report.forbidden_findings)}")
    print(f"Missing packages       : {len(report.missing_packages)}")
    print(f"App import check       : {'OK' if report.app_import_error is None else report.app_import_error}")

    if not report.ok:
        for item in report.missing_files:
            print(f"  [MISSING] {item}")
        for item in report.forbidden_findings:
            print(f"  [FORBIDDEN] {item}")
        for item in report.missing_packages:
            print(f"  [MISSING_PKG] {item}")
        return 1

    print("STATUS: PASS (K1 release hygiene and packaging verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
