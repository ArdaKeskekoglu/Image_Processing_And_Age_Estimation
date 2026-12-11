"""Additional white-box branch tests closing edge paths across K1 modules (P5-K1)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.app.config import AppSettings
from backend.app.metadata import (
    MetadataService,
    _decode_exif_value,
    _is_ai_tag,
    _is_comfyui_json,
    _strip_ns,
)
from backend.app.registry import ServiceRegistry
from backend.app.services import AnalysisService
from backend.app.validators import ImageValidationError, validate_image_bytes
from backend.schemas.analysis import (
    ErrorCode,
    ImageInfo,
    MetadataTagState,
    ModuleStatus,
    PersonResult,
)
from backend.schemas.interfaces import PersonAgeOutput


def _make_png(size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(80, 120, 160)).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(80, 120, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def test_validator_pass2_load_errors_and_invalid_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    png_bytes = _make_png()
    real_open = Image.open

    # Pass-1 invalid dimension guard (width <= 0)
    class _FakeZeroDimImg:
        format = "PNG"
        size = (0, 64)
        n_frames = 1
        is_animated = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def verify(self):
            return None

    monkeypatch.setattr(Image, "open", lambda *_a, **_kw: _FakeZeroDimImg())
    with pytest.raises(ImageValidationError) as zero_exc:
        validate_image_bytes(png_bytes)
    assert zero_exc.value.status_code == 400
    assert zero_exc.value.error_code == ErrorCode.INVALID_IMAGE

    # Pass-2 DecompressionBombError on pixel decode after pass-1 succeeds
    monkeypatch.undo()
    call_count = {"n": 0}

    class _Pass2BombImg:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def seek(self, _idx: int):
            return None

        def load(self):
            raise Image.DecompressionBombError("pass2 bomb")

    def _open_pass2_bomb(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            return _Pass2BombImg()
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", _open_pass2_bomb)
    with pytest.raises(ImageValidationError) as bomb_exc:
        validate_image_bytes(png_bytes)
    assert bomb_exc.value.status_code == 413
    assert bomb_exc.value.error_code == ErrorCode.IMAGE_RESOLUTION_EXCEEDED

    # Pass-2 OSError on truncated pixel decode
    call_count["n"] = 0

    class _Pass2CorruptImg(_Pass2BombImg):
        def load(self):
            raise OSError("truncated pixel stream")

    def _open_pass2_corrupt(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            return _Pass2CorruptImg()
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", _open_pass2_corrupt)
    with pytest.raises(ImageValidationError) as corrupt_exc:
        validate_image_bytes(png_bytes)
    assert corrupt_exc.value.status_code == 400
    assert corrupt_exc.value.error_code == ErrorCode.INVALID_IMAGE


def test_metadata_whitebox_helper_branches() -> None:
    assert _decode_exif_value("Software", None) is None
    assert _decode_exif_value("Software", 42) == "42"
    assert _decode_exif_value("Software", object()) is None
    assert _decode_exif_value("UserComment", b"UNICODE\x00Hello AI") == "Hello AI"
    assert _decode_exif_value("UserComment", b"plain utf8 text") == "plain utf8 text"
    assert _decode_exif_value("UserComment", b"\x00\x01\x02\x03\x04\x05\x06\x07\x08") is None
    assert _decode_exif_value("UserComment", b"\x00\x00") is None

    assert _is_comfyui_json("not json") is False
    assert _is_comfyui_json("{broken json") is False
    assert _is_comfyui_json("[1, 2, 3]") is False
    assert _is_ai_tag("ai_generated", "true") is True
    assert _is_ai_tag("ai_generated", "false") is False

    assert _strip_ns("{http://ns.adobe.com/xap/1.0/}CreatorTool") == "CreatorTool"
    assert _strip_ns("xmp:CreatorTool") == "CreatorTool"
    assert _strip_ns("CreatorTool") == "CreatorTool"


def test_metadata_raw_jpeg_xmp_sub_ifd_error_and_open_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = MetadataService()
    info_jpg = ImageInfo(format="JPEG", width=64, height=64)

    # Raw embedded <x:xmpmeta> with direct element text + duplicate value + raw bytes
    xmp_raw = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        b' xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
        b"<rdf:Description><xmp:CreatorTool>Flux.1 Generator</xmp:CreatorTool>"
        b"<xmp:CreatorTool>Flux.1 Generator</xmp:CreatorTool>"
        b"<xmp:Label>   </xmp:Label></rdf:Description>"
        b"</rdf:RDF></x:xmpmeta>"
    )
    res_xmp = svc.analyze(_make_jpeg() + xmp_raw, info_jpg)
    assert res_xmp.status == ModuleStatus.OK
    assert res_xmp.tag_state == MetadataTagState.FOUND
    xmp_hits = [f for f in res_xmp.findings if f.source == "XMP" and f.field == "CreatorTool"]
    assert len(xmp_hits) == 1

    # EXIF sub-IFD failure branch
    class _BrokenSubIfdExif(dict):
        def get_ifd(self, _tag: int):
            raise ValueError("corrupt exif sub-ifd")

    fake_exif = _BrokenSubIfdExif({0x0131: "", 0x8769: 123})
    monkeypatch.setattr(Image.Image, "getexif", lambda _self: fake_exif)
    res_sub = svc.analyze(_make_jpeg(), info_jpg)
    assert res_sub.status == ModuleStatus.ERROR
    assert res_sub.tag_state == MetadataTagState.UNREADABLE
    assert "EXIF_SUB_IFD" in (res_sub.error_detail or "")
    monkeypatch.undo()

    # Image.open failure branch inside MetadataService
    monkeypatch.setattr(Image, "open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("open fail")))
    res_open = svc.analyze(b"broken", info_jpg)
    assert res_open.status == ModuleStatus.ERROR
    assert res_open.tag_state == MetadataTagState.UNREADABLE
    assert "IMAGE_OPEN" in (res_open.error_detail or "")


def test_metadata_gif_str_and_non_string_comment_branches() -> None:
    svc = MetadataService()
    findings = []

    class _FakeImg:
        def __init__(self, comment):
            self.info = {"comment": comment}
            self.text = {"bad_val": 123}

    svc._extract_gif_comment(_FakeImg("AI-generated gif text"), findings)
    svc._extract_gif_comment(_FakeImg(12345), findings)
    svc._extract_gif_comment(_FakeImg("   "), findings)
    svc._extract_png_text(_FakeImg(None), findings)

    assert len(findings) == 1
    assert findings[0].source == "GIF_COMMENT"
    assert findings[0].is_ai_tag is True


def test_services_zero_timeout_and_contract_violation_branches() -> None:
    class _BadMeta:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo):
            return "not a MetadataResult"

    class _BadClassical:
        algorithm_name = "ORB"

        def analyze(self, image_bytes: bytes, image_info: ImageInfo):
            return {"invalid": True}

    class _DupPerson:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            return PersonAgeOutput(
                status=ModuleStatus.OK,
                person_count=2,
                persons=[
                    PersonResult(id=1, bbox=(1, 1, 20, 20), detection_score=0.9, age_estimate=None, age_status=ModuleStatus.UNAVAILABLE),
                    PersonResult(id=1, bbox=(25, 1, 50, 20), detection_score=0.8, age_estimate=None, age_status=ModuleStatus.UNAVAILABLE),
                ],
            )

    cfg = AppSettings(module_timeout_seconds=0.0)
    svc = AnalysisService(
        settings=cfg,
        metadata_analyzer=_BadMeta(),
        classical_analyzer=_BadClassical(),
        person_age_analyzer=_DupPerson(),
    )
    resp = svc.analyze(_make_png())
    assert resp.metadata.status == ModuleStatus.ERROR
    assert resp.classical.status == ModuleStatus.ERROR
    assert resp.person_count is None
    assert resp.person_detection_status == ModuleStatus.ERROR

    # Out-of-bounds person bbox & wrong PersonAgeOutput return type
    class _OobPerson:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> PersonAgeOutput:
            return PersonAgeOutput(
                status=ModuleStatus.OK,
                person_count=1,
                persons=[
                    PersonResult(id=1, bbox=(1, 1, 999, 20), detection_score=0.9, age_estimate=None, age_status=ModuleStatus.UNAVAILABLE)
                ],
            )

    class _WrongPersonType:
        def analyze(self, image_bytes: bytes, image_info: ImageInfo):
            return "wrong"

    resp_oob = AnalysisService(settings=cfg, person_age_analyzer=_OobPerson()).analyze(_make_png())
    assert resp_oob.person_count is None
    assert resp_oob.person_detection_status == ModuleStatus.ERROR

    resp_wrong = AnalysisService(settings=cfg, person_age_analyzer=_WrongPersonType()).analyze(_make_png())
    assert resp_wrong.person_count is None
    assert resp_wrong.person_detection_status == ModuleStatus.ERROR


def test_registry_direct_edge_branches() -> None:
    # Direct empty ai_analyzers list + load-error injected component
    class _LoadErrAI:
        model_name = "broken"
        is_load_error = True

        def analyze(self, image_bytes: bytes, image_info: ImageInfo):
            raise RuntimeError("broken")

    reg_empty = ServiceRegistry.build(ai_analyzers=[])
    assert {d.key: d for d in reg_empty.descriptors}["ai_models"].mode == "mock"

    reg_err = ServiceRegistry.build(ai_analyzers=[_LoadErrAI()])
    assert {d.key: d for d in reg_err.descriptors}["ai_models"].mode == "error"

    # K3 missing inner dependency (e.g. ultralytics) + K2 unexpected ImportError
    def _dep_missing_importer(name: str):
        if name == "backend.forgery":
            raise SyntaxError("bad k2 file")
        if name == "backend.person_age":
            err = ModuleNotFoundError("No module named 'ultralytics'")
            err.name = "ultralytics"
            raise err
        raise ModuleNotFoundError(name=name)

    reg_dep = ServiceRegistry.build(module_importer=_dep_missing_importer)
    by_key = {d.key: d for d in reg_dep.descriptors}
    assert by_key["classical"].mode == "error"
    assert by_key["ai_models"].mode == "error"
    assert by_key["person_age"].mode == "error"
