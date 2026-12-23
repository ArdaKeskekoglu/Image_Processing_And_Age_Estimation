"""Content-based image validation enforcing format, magic-byte forensics, limits, and GIF policy (US-01)."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.app.config import AppSettings
from backend.schemas.analysis import ErrorCode, ImageInfo

GIF_FIRST_FRAME_POLICY_NOTE = "GIF görüntülerde yalnızca ilk kare (kare 0) analiz edilir."
DECODE_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError)

EXTENSION_TO_FORMAT: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jpe": "JPEG",
    ".png": "PNG",
    ".gif": "GIF",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".ico": "ICO",
}

EXPECTED_MAGIC_DESCRIPTIONS: dict[str, str] = {
    "PNG": "89 50 4E 47 0D 0A 1A 0A",
    "JPEG": "FF D8 FF",
    "GIF": "47 49 46 38 (GIF87a/GIF89a)",
    "WEBP": "52 49 46 46 .. 57 45 42 50 (RIFF/WEBP)",
}

BINARY_SIGNATURES: tuple[tuple[bytes, str, str], ...] = (
    (b"%PDF-", "PDF belgesi", "PDF (%PDF-)"),
    (b"PK\x03\x04", "ZIP arşivi veya Office belgesi (DOCX/XLSX/ZIP)", "ZIP/Office (PK..)"),
    (b"PK\x05\x06", "boş ZIP arşivi", "ZIP (PK..)"),
    (b"Rar!\x1a\x07", "RAR arşivi", "RAR"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip arşivi", "7Z"),
    (b"\x1f\x8b", "GZIP sıkıştırılmış dosyası", "GZIP"),
    (b"MZ", "çalıştırılabilir Windows dosyası (EXE/DLL)", "EXE/DLL (MZ)"),
    (b"\x7fELF", "çalıştırılabilir ELF ikili dosyası", "ELF"),
    (b"SQLite format 3\x00", "SQLite veritabanı dosyası", "SQLite"),
    (b"ID3", "MP3 ses dosyası", "MP3 (ID3)"),
    (b"OggS", "OGG medya dosyası", "OGG"),
    (b"fLaC", "FLAC ses dosyası", "FLAC"),
)


class ImageValidationError(Exception):
    """Structured validation error mapped directly to HTTP 400 / 413 / 415 responses."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: ErrorCode,
        message: str,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.detail = detail


@dataclass(frozen=True)
class ValidatedImage:
    """In-memory validated image metadata and raw bytes (never persisted by default)."""

    image_info: ImageInfo
    raw_bytes: bytes
    validation_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _HeaderInspection:
    detected_format: str
    width: int
    height: int
    is_animated: bool


def _extract_extension(filename: str | None) -> str | None:
    """Return normalized lowercase extension (e.g. '.png') from filename, or None."""
    if not filename:
        return None
    suffix = Path(filename.strip()).suffix.lower()
    return suffix or None


def _detect_image_magic(image_bytes: bytes) -> str | None:
    """Inspect leading magic bytes for common raster image headers."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "GIF"
    if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "WEBP"
    if image_bytes.startswith(b"BM"):
        return "BMP"
    return None


def _format_header_evidence(image_bytes: bytes, max_bytes: int = 8) -> str:
    """Render first bytes safely as hex plus printable ASCII preview when readable."""
    head = image_bytes[:max_bytes]
    hex_str = " ".join(f"{b:02X}" for b in head)
    ascii_chars = "".join(chr(b) if 32 <= b <= 126 else "." for b in head)
    printable_count = sum(1 for b in head if 32 <= b <= 126)
    if head and printable_count >= max(2, len(head) // 2):
        safe_ascii = ascii_chars.replace('"', "'")
        return f"{hex_str} (ASCII: '{safe_ascii}')"
    return hex_str


def _classify_text_payload(text: str, full_bytes_len: int, is_utf16: bool = False) -> tuple[str, str]:
    """Identify structured text types (HTML/SVG/XML/JSON/script) vs plain TXT."""
    stripped = text.lstrip("\ufeff \t\r\n")
    lower = stripped.lower()
    if lower.startswith(("<!doctype html", "<html", "<head", "<body", "<script")):
        return "HTML web sayfası", "HTML"
    if lower.startswith("<svg") or (lower.startswith("<?xml") and "<svg" in lower[:300]):
        return "SVG vektör/XML metin dosyası", "SVG"
    if lower.startswith("<?xml"):
        return "XML metin dosyası", "XML"
    if lower.startswith("#!"):
        return "metin betiği (script)", "SCRIPT"
    if lower.startswith(("{", "[")) and full_bytes_len <= 65_536:
        try:
            json.loads(stripped)
        except ValueError:
            pass
        else:
            return "JSON metin dosyası", "JSON"
    if is_utf16:
        return "düz metin (TXT, UTF-16) dosyası", "TXT (UTF-16)"
    return "düz metin (TXT) dosyası", "TXT"


TURKISH_CP1254_BYTES: frozenset[int] = frozenset(
    {0xC7, 0xD0, 0xD6, 0xDC, 0xDD, 0xDE, 0xE7, 0xF0, 0xF6, 0xFC, 0xFD, 0xFE}
)


def _is_mostly_printable(text: str) -> bool:
    if not text:
        return False
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\r\n\t")
    return (printable / len(text)) >= 0.90


def _looks_like_legacy_text_bytes(sample: bytes) -> bool:
    """Detect ASCII + Windows-1254 Turkish plain text when UTF-8 decoding fails."""
    if not sample:
        return False
    text_like = sum(
        1
        for b in sample
        if (32 <= b <= 126) or b in (9, 10, 13) or b in TURKISH_CP1254_BYTES
    )
    return (text_like / len(sample)) >= 0.95


def _classify_non_image_content(image_bytes: bytes) -> tuple[str, str]:
    """Detect real underlying content type for non-image payloads (TXT, PDF, ZIP, HTML, etc.)."""
    for sig, label, code in BINARY_SIGNATURES:
        if image_bytes.startswith(sig):
            return label, code

    if len(image_bytes) >= 12 and image_bytes[4:8] == b"ftyp":
        return "MP4/MOV video veya HEIF kapsayıcı dosyası", "MP4/MOV/HEIF (ftyp)"
    if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WAVE":
        return "WAV ses dosyası", "WAV (RIFF/WAVE)"

    sample = image_bytes[:4096]
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            decoded_u16 = sample.decode("utf-16")
        except UnicodeDecodeError:
            decoded_u16 = ""
        if _is_mostly_printable(decoded_u16):
            return _classify_text_payload(decoded_u16, len(image_bytes), is_utf16=True)

    if b"\x00" not in sample:
        try:
            decoded_u8 = sample.decode("utf-8")
        except UnicodeDecodeError:
            decoded_u8 = ""
        if _is_mostly_printable(decoded_u8):
            return _classify_text_payload(decoded_u8, len(image_bytes), is_utf16=False)
        if _looks_like_legacy_text_bytes(sample):
            decoded_cp = sample.decode("cp1254", errors="ignore")
            return _classify_text_payload(decoded_cp, len(image_bytes), is_utf16=False)

    return "bilinmeyen ikili (binary) veri", "BINARY"


def _build_invalid_header_error(
    image_bytes: bytes,
    filename: str | None,
    exc: Exception,
) -> ImageValidationError:
    """Build a forensic HTTP 400 error explaining WHY a file is fake or structurally broken."""
    ext = _extract_extension(filename)
    expected_fmt = EXTENSION_TO_FORMAT.get(ext) if ext else None
    magic_fmt = _detect_image_magic(image_bytes)
    header_ev = _format_header_evidence(image_bytes)

    if magic_fmt is not None:
        if ext and expected_fmt and expected_fmt != magic_fmt:
            message = (
                f"Sahte veya bozuk görüntü tespit edildi: Dosya '{ext}' uzantısına sahip, "
                f"başlığı {magic_fmt} imzası taşıyor ancak geçerli bir {magic_fmt} yapısına "
                "sahip değil (bozuk veya eksik)."
            )
        else:
            message = (
                f"Sahte veya bozuk {magic_fmt} dosyası tespit edildi: Dosya {magic_fmt} başlık "
                "imzasıyla başlıyor ancak yapısal doğrulamadan geçemedi (chunk/başlık bozuk, "
                "dosya yarıda kesilmiş veya sahte başlık eklenmiş)."
            )
        detail = (
            f"stage=header_verify, header_magic={magic_fmt}, "
            f"header_bytes={header_ev}, reason={type(exc).__name__}"
        )
        return ImageValidationError(
            status_code=400,
            error_code=ErrorCode.INVALID_IMAGE,
            message=message,
            detail=detail,
        )

    content_label, content_code = _classify_non_image_content(image_bytes)
    if ext and expected_fmt:
        expected_sig = EXPECTED_MAGIC_DESCRIPTIONS.get(expected_fmt)
        sig_note = f"Beklenen {expected_fmt} başlık imzası ({expected_sig}) bulunamadı; " if expected_sig else ""
        message = (
            f"Sahte görüntü dosyası tespit edildi: Dosya '{ext}' uzantısına sahip ancak "
            f"içeriği geçerli bir {expected_fmt} görüntüsü değil; {content_label} olarak algılandı."
        )
        detail = (
            f"{sig_note}tespit edilen içerik: {content_code}; "
            f"dosya başlangıcı: {header_ev} (uzantı sonradan değiştirilmiş olabilir)."
        )
    else:
        message = (
            f"Geçersiz görüntü dosyası: Dosya geçerli bir görüntü değil; "
            f"{content_label} olarak algılandı."
        )
        detail = (
            f"Geçerli JPEG/PNG/GIF başlık imzası bulunamadı; tespit edilen içerik: {content_code}; "
            f"dosya başlangıcı: {header_ev}."
        )

    return ImageValidationError(
        status_code=400,
        error_code=ErrorCode.INVALID_IMAGE,
        message=message,
        detail=detail,
    )


def _build_corrupt_stream_error(
    image_bytes: bytes,
    detected_format: str,
    filename: str | None,
    exc: Exception,
) -> ImageValidationError:
    """Build a forensic HTTP 400 error when pixel stream decoding fails after Pass 1."""
    ext = _extract_extension(filename)
    ext_note = f" ('{ext}')" if ext else ""
    header_ev = _format_header_evidence(image_bytes)
    return ImageValidationError(
        status_code=400,
        error_code=ErrorCode.INVALID_IMAGE,
        message=(
            f"Bozuk veya yarıda kesilmiş {detected_format} görüntüsü tespit edildi{ext_note}: "
            "Başlık imzası mevcut ancak piksel verisi eksik veya bozuk olduğu için okunamadı."
        ),
        detail=(
            f"stage=pixel_decode, detected_format={detected_format}, "
            f"header_bytes={header_ev}, reason={type(exc).__name__}"
        ),
    )


def _build_extension_mismatch_warning(filename: str | None, detected_format: str) -> str | None:
    """Warn transparently when an allowed real image uses a different format's file extension."""
    ext = _extract_extension(filename)
    if not ext:
        return None
    expected_fmt = EXTENSION_TO_FORMAT.get(ext)
    if not expected_fmt or expected_fmt == detected_format:
        return None
    sig = EXPECTED_MAGIC_DESCRIPTIONS.get(detected_format, detected_format)
    return (
        f"Uzantı-içerik uyuşmazlığı tespit edildi: Dosya '{ext}' uzantısı taşıyor ancak "
        f"gerçek ikili içeriği {detected_format} formatında (imza: {sig}); "
        "dosya uzantısı sonradan değiştirilmiş olabilir."
    )


def _resolution_exceeded_error(cfg: AppSettings, detail: str) -> ImageValidationError:
    return ImageValidationError(
        status_code=413,
        error_code=ErrorCode.IMAGE_RESOLUTION_EXCEEDED,
        message=f"Görüntü çözünürlüğü {cfg.max_megapixels:g} megapiksel sınırını aşıyor.",
        detail=detail,
    )


def _inspect_and_verify_header(
    image_bytes: bytes,
    cfg: AppSettings,
    filename: str | None = None,
) -> _HeaderInspection:
    """Pass 1: Read real format, dimensions, animation flags, and run structural verify()."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            detected_format = (img.format or "").upper()
            width, height = img.size
            n_frames = int(getattr(img, "n_frames", 1))
            is_animated_flag = bool(getattr(img, "is_animated", False)) or n_frames > 1

            allowed_formats = cfg.effective_allowed_formats
            if detected_format not in allowed_formats:
                allowed_text = ", ".join(allowed_formats)
                ext = _extract_extension(filename)
                expected_fmt = EXTENSION_TO_FORMAT.get(ext) if ext else None
                header_ev = _format_header_evidence(image_bytes)
                if ext and expected_fmt and expected_fmt != detected_format:
                    msg = (
                        f"Sahte uzantılı desteklenmeyen görüntü tespit edildi: Dosya '{ext}' "
                        f"uzantısı taşıyor ancak gerçek içeriği {detected_format or 'bilinmiyor'} "
                        f"formatında. İzinli formatlar: {allowed_text}."
                    )
                    det = (
                        f"declared_extension={ext}, detected_format={detected_format or 'UNKNOWN'}, "
                        f"header_bytes={header_ev}"
                    )
                else:
                    msg = (
                        f"Desteklenmeyen görüntü formatı: {detected_format or 'bilinmiyor'}. "
                        f"İzinli formatlar: {allowed_text}."
                    )
                    det = f"detected_format={detected_format or 'UNKNOWN'}, header_bytes={header_ev}"
                raise ImageValidationError(
                    status_code=415,
                    error_code=ErrorCode.UNSUPPORTED_MEDIA_TYPE,
                    message=msg,
                    detail=det,
                )

            if width <= 0 or height <= 0:
                raise ImageValidationError(
                    status_code=400,
                    error_code=ErrorCode.INVALID_IMAGE,
                    message="Görüntü boyutları geçersiz.",
                    detail=f"width={width}, height={height}",
                )

            pixel_count = width * height
            if pixel_count > cfg.max_pixels:
                actual_mp = pixel_count / 1_000_000.0
                raise _resolution_exceeded_error(
                    cfg,
                    f"megapixels={actual_mp:.2f}, max_megapixels={cfg.max_megapixels:g}",
                )

            img.verify()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise _resolution_exceeded_error(cfg, type(exc).__name__) from exc
    except DECODE_ERRORS as exc:
        raise _build_invalid_header_error(image_bytes, filename, exc) from exc

    return _HeaderInspection(
        detected_format=detected_format,
        width=width,
        height=height,
        is_animated=is_animated_flag,
    )


def _decode_first_frame(
    image_bytes: bytes,
    detected_format: str,
    cfg: AppSettings,
    filename: str | None = None,
) -> None:
    """Pass 2: Decode pixel buffer (first frame only for GIF) to catch truncated streams."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if detected_format == "GIF" and cfg.gif_analyze_first_frame_only:
                img.seek(0)
            img.load()
    except Image.DecompressionBombError as exc:
        raise _resolution_exceeded_error(cfg, type(exc).__name__) from exc
    except DECODE_ERRORS as exc:
        raise _build_corrupt_stream_error(image_bytes, detected_format, filename, exc) from exc


def validate_image_bytes(
    image_bytes: bytes,
    settings: AppSettings | None = None,
    filename: str | None = None,
) -> ValidatedImage:
    """Validate uploaded bytes by inspecting actual file content with Pillow and magic-byte forensics."""
    cfg = settings or AppSettings()
    file_size = len(image_bytes)

    if file_size == 0:
        raise ImageValidationError(
            status_code=400,
            error_code=ErrorCode.INVALID_IMAGE,
            message="Boş dosya yüklenemez (0 bayt). Lütfen geçerli bir görüntü seçin.",
            detail="file_size_bytes=0",
        )

    if file_size > cfg.max_file_size_bytes:
        raise ImageValidationError(
            status_code=413,
            error_code=ErrorCode.FILE_TOO_LARGE,
            message=f"Dosya boyutu {cfg.max_file_size_mb:g} MB sınırını aşıyor.",
            detail=f"file_size_bytes={file_size}, max_bytes={cfg.max_file_size_bytes}",
        )

    header = _inspect_and_verify_header(image_bytes, cfg, filename=filename)
    _decode_first_frame(image_bytes, header.detected_format, cfg, filename=filename)

    is_gif = header.detected_format == "GIF"
    gif_first_frame = is_gif and cfg.gif_analyze_first_frame_only
    image_info = ImageInfo(
        format=header.detected_format,
        width=header.width,
        height=header.height,
        file_size_bytes=file_size,
        is_animated=is_gif and header.is_animated,
        frame_analyzed=0 if gif_first_frame else None,
        frame_policy_note=GIF_FIRST_FRAME_POLICY_NOTE if gif_first_frame else None,
    )
    mismatch_warning = _build_extension_mismatch_warning(filename, header.detected_format)
    validation_warnings = (mismatch_warning,) if mismatch_warning else ()
    return ValidatedImage(
        image_info=image_info,
        raw_bytes=image_bytes,
        validation_warnings=validation_warnings,
    )
