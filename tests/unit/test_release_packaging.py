"""Unit tests for Phase 7 release hygiene, packaging metadata, and verifier script (P7-K1)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from backend.app.config import AppSettings
from scripts.verify_release import (
    parse_requirement_names,
    scan_forbidden_artifacts,
    verify_repository,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_real_repository_passes_k1_release_verification() -> None:
    report = verify_repository(REPO_ROOT, check_runtime_app=True)
    assert report.missing_files == ()
    assert report.forbidden_findings == ()
    assert report.missing_packages == ()
    assert report.app_import_error is None
    assert report.ok is True


def test_pyproject_metadata_matches_app_version_and_requirements() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["version"] == AppSettings().app_version

    req_names = set(parse_requirement_names(REPO_ROOT / "requirements.txt"))
    pyproject_deps = {
        dep.split("==")[0].strip().lower()
        for dep in [*project["dependencies"], *project["optional-dependencies"]["test"]]
    }
    assert req_names == pyproject_deps


def test_release_verifier_detects_forbidden_weights_secrets_and_missing_files(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "fake_model.pt").write_bytes(b"weights")
    (tmp_path / "requirements.txt").write_text("nonexistent_pkg_xyz_999==1.0.0\n", encoding="utf-8")

    forbidden = scan_forbidden_artifacts(tmp_path)
    assert "forbidden_path:.env" in forbidden
    assert "forbidden_path:uploads" in forbidden
    assert "model_weight:fake_model.pt" in forbidden

    report = verify_repository(tmp_path, check_runtime_app=False)
    assert report.ok is False
    assert len(report.missing_files) > 0
    assert "nonexistent_pkg_xyz_999" in report.missing_packages
