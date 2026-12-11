"""Metadata & AI-tag inspection service for US-04 (Phase 2 / P2-K1).

Inspects EXIF, PNG text chunks, GIF comments, XMP packets (with XXE protection),
and C2PA/JUMBF provenance markers strictly in memory. Separates 'found',
'not_found' (explicitly NOT proof of authenticity), and 'unreadable' states.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from typing import Any

from PIL import ExifTags, Image

from backend.schemas.analysis import (
    ImageInfo,
    MetadataFinding,
    MetadataResult,
    MetadataTagState,
    ModuleStatus,
)

MAX_VALUE_LENGTH = 400
EXIF_SUB_IFD_TAG = 0x8769

# Allowed informative EXIF tags (avoids binary thumbnail/offset noise)
TEXTUAL_EXIF_TAGS: frozenset[str] = frozenset(
    {
        "Software",
        "ImageDescription",
        "Artist",
        "Copyright",
        "Make",
        "Model",
        "DateTime",
        "DateTimeOriginal",
        "UserComment",
        "XPTitle",
        "XPComment",
        "XPAuthor",
        "XPKeywords",
        "XPSubject",
        "ProcessingSoftware",
        "CameraOwnerName",
    }
)

XP_UTF16_TAGS: frozenset[str] = frozenset(
    {"XPTitle", "XPComment", "XPAuthor", "XPKeywords", "XPSubject"}
)

AI_DIGITAL_SOURCE_TERMS: tuple[str, ...] = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
)

AI_INDICATOR_PATTERN = re.compile(
    r"("
    r"midjourney|"
    r"dall[-·\s]?e|"
    r"stable\s*diffusion|"
    r"comfyui|"
    r"automatic1111|"
    r"invokeai|"
    r"adobe\s+firefly|"
    r"\bfirefly\b|"
    r"\bimagen\b|"
    r"made\s+with\s+google\s+ai|"
    r"google\s+ai|"
    r"\bideogram\b|"
    r"leonardo\.ai|"
    r"bing\s+image\s+creator|"
    r"chatgpt|"
    r"\bopenai\b|"
    r"novelai|"
    r"dreamstudio|"
    r"runway\s*ml|"
    r"flux\.1|"
    r"trainedalgorithmicmedia|"
    r"compositewithtrainedalgorithmicmedia|"
    r"ai[-\s]*generated|"
    r"generated\s+by\s+ai|"
    r"synthetic\s+media|"
    r"yapay\s+zek[aâ]"
    r")",
    re.IGNORECASE,
)

XMP_START_MARKER = b"<x:xmpmeta"
XMP_END_MARKER = b"</x:xmpmeta>"
UNSAFE_XML_PATTERN = re.compile(rb"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)

# XMP element/attribute local names relevant to provenance and AI metadata
XMP_INTERESTING_FIELDS: frozenset[str] = frozenset(
    {
        "DigitalSourceType",
        "CreatorTool",
        "Software",
        "softwareAgent",
        "action",
        "description",
        "creator",
        "Credit",
        "Producer",
        "Label",
        "Source",
        "title",
        "subject",
        "parameters",
        "ai_generated",
    }
)

NOT_FOUND_MESSAGE = (
    "Dosya metadata alanında yapay zekâ etiketi bulunamadı. "
    "AI etiketi bulunmaması görüntünün gerçek olduğuna dair kanıt değildir "
    "(metadata silinmiş veya hiç yazılmamış olabilir)."
)
UNREADABLE_MESSAGE = (
    "Dosyadaki metadata bloğu bozuk veya okunamadı. "
    "Bu durum etiket bulunmamasıyla aynı değildir ve gerçeklik kanıtı değildir."
)


def _truncate(text: str, max_len: int = MAX_VALUE_LENGTH) -> str:
    cleaned = " ".join(text.replace("\x00", "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _decode_exif_value(tag_name: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.replace("\x00", "").strip()
        return stripped or None
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if tag_name in XP_UTF16_TAGS:
            text = raw.decode("utf-16le", errors="ignore").replace("\x00", "").strip()
            return text or None
        if tag_name == "UserComment":
            for prefix, enc in (
                (b"ASCII\x00\x00\x00", "ascii"),
                (b"UNICODE\x00", "utf-8"),
                (b"JIS\x00\x00\x00\x00\x00", "shift_jis"),
            ):
                if raw.startswith(prefix):
                    body = raw[len(prefix) :]
                    text = body.decode(enc, errors="ignore").replace("\x00", "").strip()
                    return text or None
        text = raw.decode("utf-8", errors="ignore").replace("\x00", "").strip()
        # Reject binary blobs with excessive non-printable bytes
        if not text:
            return None
        printable_ratio = sum(ch.isprintable() or ch.isspace() for ch in text) / len(text)
        return text if printable_ratio >= 0.85 else None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _is_comfyui_json(raw_value: str) -> bool:
    stripped = raw_value.strip()
    if not stripped.startswith("{"):
        return False
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    if "nodes" in parsed and "links" in parsed:
        return True
    return any(isinstance(v, dict) and "class_type" in v for v in parsed.values())


def _is_stable_diffusion_parameters(raw_value: str) -> bool:
    lower = raw_value.lower()
    return "steps:" in lower and any(
        token in lower for token in ("sampler:", "cfg scale:", "seed:", "model:")
    )


def _is_ai_tag(field: str, raw_value: str) -> bool:
    field_lower = field.strip().lower()
    value_lower = raw_value.strip().lower()

    if field_lower in {"digitalsourcetype", "digital_source_type"}:
        if any(term in value_lower for term in AI_DIGITAL_SOURCE_TERMS):
            return True

    if field_lower in {"ai_generated", "aigenerated"}:
        if value_lower in {"true", "1", "yes", "evet"} or "ai" in value_lower:
            return True

    if field_lower == "parameters" and _is_stable_diffusion_parameters(raw_value):
        return True

    if field_lower in {"prompt", "workflow"} and _is_comfyui_json(raw_value):
        return True

    return bool(AI_INDICATOR_PATTERN.search(raw_value))


def _strip_ns(tag_or_attr: str) -> str:
    if "}" in tag_or_attr:
        return tag_or_attr.rsplit("}", 1)[1]
    if ":" in tag_or_attr:
        return tag_or_attr.rsplit(":", 1)[1]
    return tag_or_attr


def _extract_xmp_packets(img: Image.Image, image_bytes: bytes) -> tuple[list[bytes], list[str]]:
    packets: list[bytes] = []
    errors: list[str] = []

    # 1. Check Pillow info / PNG text containers
    for key in ("xmp", "XML:com.adobe.xmp"):
        val = img.info.get(key)
        if isinstance(val, bytes) and val.strip():
            packets.append(val)
        elif isinstance(val, str) and val.strip():
            packets.append(val.encode("utf-8", errors="ignore"))

    png_text = getattr(img, "text", None)
    if isinstance(png_text, dict):
        xmp_text = png_text.get("XML:com.adobe.xmp")
        if isinstance(xmp_text, str) and xmp_text.strip():
            encoded = xmp_text.encode("utf-8", errors="ignore")
            if encoded not in packets:
                packets.append(encoded)

    # 2. Scan raw bytes for embedded <x:xmpmeta ...>...</x:xmpmeta>
    start = image_bytes.find(XMP_START_MARKER)
    while start != -1:
        end = image_bytes.find(XMP_END_MARKER, start)
        if end == -1:
            errors.append("XMP: kapanmamış veya kesik <x:xmpmeta> paketi")
            break
        packet = image_bytes[start : end + len(XMP_END_MARKER)]
        if packet not in packets:
            packets.append(packet)
        start = image_bytes.find(XMP_START_MARKER, end + len(XMP_END_MARKER))

    return packets, errors


def _parse_xmp_packet(packet: bytes) -> tuple[list[MetadataFinding], list[str]]:
    findings: list[MetadataFinding] = []
    errors: list[str] = []

    if UNSAFE_XML_PATTERN.search(packet):
        errors.append("XMP: güvenlik nedeniyle DOCTYPE/ENTITY içeren XML reddedildi")
        return findings, errors

    try:
        root = ET.fromstring(packet.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, ET.ParseError) as exc:
        errors.append(f"XMP: ayrıştırma hatası ({type(exc).__name__})")
        return findings, errors

    seen: set[tuple[str, str]] = set()

    def _record(field: str, raw_val: str) -> None:
        cleaned_raw = raw_val.strip()
        if not cleaned_raw:
            return
        display_val = _truncate(cleaned_raw)
        key = (field, display_val)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            MetadataFinding(
                source="XMP",
                field=field,
                value=display_val,
                is_ai_tag=_is_ai_tag(field, cleaned_raw),
            )
        )

    for elem in root.iter():
        local_name = _strip_ns(elem.tag)

        # Element attributes (common in RDF/XMP: xmp:CreatorTool="...", iptcExt:DigitalSourceType="...")
        for attr_name, attr_val in elem.attrib.items():
            attr_local = _strip_ns(attr_name)
            if attr_local in XMP_INTERESTING_FIELDS or _is_ai_tag(attr_local, attr_val):
                _record(attr_local, attr_val)

        # Direct text on interesting elements or rdf:li children inside interesting containers
        if local_name in XMP_INTERESTING_FIELDS:
            direct_text = (elem.text or "").strip()
            if direct_text:
                _record(local_name, direct_text)
            for child in elem.iter():
                if _strip_ns(child.tag) == "li" and (child.text or "").strip():
                    _record(local_name, child.text.strip())

    return findings, errors


def _detect_c2pa_markers(image_bytes: bytes) -> list[MetadataFinding]:
    lower = image_bytes.lower()
    has_c2pa = b"c2pa" in lower and (
        b"jumb" in lower or b"c2pa." in lower or b"urn:uuid:c2pa" in lower
    )
    if not has_c2pa:
        return []

    has_ai_assertion = any(
        marker in lower
        for marker in (
            b"trainedalgorithmicmedia",
            b"compositewithtrainedalgorithmicmedia",
            b"c2pa.ai_generative_training",
            b"c2pa.created",
        )
    ) and any(
        ai_term in lower
        for ai_term in (
            b"trainedalgorithmicmedia",
            b"compositewithtrainedalgorithmicmedia",
            b"algorithmicmedia",
        )
    )

    if has_ai_assertion:
        return [
            MetadataFinding(
                source="C2PA",
                field="provenance_marker",
                value=(
                    "C2PA/JUMBF içinde yapay zekâ üretim belirteci (trainedAlgorithmicMedia) tespit edildi. "
                    "Not: Kriptografik imza doğrulaması yapılmamıştır."
                ),
                is_ai_tag=True,
            )
        ]

    return [
        MetadataFinding(
            source="C2PA",
            field="provenance_marker",
            value=(
                "C2PA/JUMBF provenance başlığı tespit edildi (AI üretim etiketi doğrulanmadı). "
                "Not: Kriptografik imza doğrulaması yapılmamıştır."
            ),
            is_ai_tag=False,
        )
    ]


class MetadataService:
    """US-04 metadata extractor implementing the shared MetadataAnalyzer interface."""

    is_mock: bool = False

    def analyze(self, image_bytes: bytes, image_info: ImageInfo) -> MetadataResult:
        findings: list[MetadataFinding] = []
        unreadable_errors: list[str] = []

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                self._extract_exif(img, findings, unreadable_errors)
                self._extract_png_text(img, findings)
                self._extract_gif_comment(img, findings)
                xmp_packets, xmp_scan_errors = _extract_xmp_packets(img, image_bytes)
                unreadable_errors.extend(xmp_scan_errors)
                for packet in xmp_packets:
                    xmp_findings, xmp_parse_errors = _parse_xmp_packet(packet)
                    findings.extend(xmp_findings)
                    unreadable_errors.extend(xmp_parse_errors)
        except Exception as exc:
            unreadable_errors.append(f"IMAGE_OPEN: {type(exc).__name__}")

        findings.extend(_detect_c2pa_markers(image_bytes))

        ai_findings = [item for item in findings if item.is_ai_tag]

        if unreadable_errors and not ai_findings:
            return MetadataResult(
                status=ModuleStatus.ERROR,
                findings=findings,
                tag_state=MetadataTagState.UNREADABLE,
                message=UNREADABLE_MESSAGE,
                error_detail="; ".join(unreadable_errors),
            )

        if ai_findings:
            if unreadable_errors:
                return MetadataResult(
                    status=ModuleStatus.UNCERTAIN,
                    findings=findings,
                    tag_state=MetadataTagState.FOUND,
                    message=(
                        f"Bazı metadata blokları okunamadı; ancak okunabilen alanlarda "
                        f"{len(ai_findings)} adet yapay zekâ/üretim etiketi bulundu."
                    ),
                    error_detail="; ".join(unreadable_errors),
                )
            return MetadataResult(
                status=ModuleStatus.OK,
                findings=findings,
                tag_state=MetadataTagState.FOUND,
                message=(
                    f"Dosya yapısında {len(ai_findings)} adet yapay zekâ/üretim etiketi bulundu. "
                    "Metadata değiştirilebilir veya silinebilir; sonuç tek başına kesin kanıt değildir."
                ),
            )

        return MetadataResult(
            status=ModuleStatus.OK,
            findings=findings,
            tag_state=MetadataTagState.NOT_FOUND,
            message=NOT_FOUND_MESSAGE,
        )

    def _extract_exif(
        self,
        img: Image.Image,
        findings: list[MetadataFinding],
        unreadable_errors: list[str],
    ) -> None:
        try:
            exif = img.getexif()
        except Exception as exc:
            unreadable_errors.append(f"EXIF: {type(exc).__name__}")
            return

        if not exif:
            return

        def _process_mapping(mapping: dict[int, Any]) -> None:
            for tag_id, raw_val in mapping.items():
                tag_name = ExifTags.TAGS.get(tag_id)
                if not tag_name or tag_name not in TEXTUAL_EXIF_TAGS:
                    continue
                decoded = _decode_exif_value(tag_name, raw_val)
                if not decoded:
                    continue
                findings.append(
                    MetadataFinding(
                        source="EXIF",
                        field=tag_name,
                        value=_truncate(decoded),
                        is_ai_tag=_is_ai_tag(tag_name, decoded),
                    )
                )

        _process_mapping(dict(exif.items()))

        if EXIF_SUB_IFD_TAG in exif:
            try:
                sub_ifd = exif.get_ifd(EXIF_SUB_IFD_TAG)
                if isinstance(sub_ifd, dict):
                    _process_mapping(sub_ifd)
            except Exception as exc:
                unreadable_errors.append(f"EXIF_SUB_IFD: {type(exc).__name__}")

    def _extract_png_text(
        self,
        img: Image.Image,
        findings: list[MetadataFinding],
    ) -> None:
        png_text = getattr(img, "text", None)
        if not isinstance(png_text, dict):
            return

        for key, raw_val in png_text.items():
            if key == "XML:com.adobe.xmp":
                continue
            if not isinstance(raw_val, str) or not raw_val.strip():
                continue
            findings.append(
                MetadataFinding(
                    source="PNG_TEXT",
                    field=str(key),
                    value=_truncate(raw_val),
                    is_ai_tag=_is_ai_tag(str(key), raw_val),
                )
            )

    def _extract_gif_comment(
        self,
        img: Image.Image,
        findings: list[MetadataFinding],
    ) -> None:
        comment = img.info.get("comment")
        if comment is None:
            return
        if isinstance(comment, (bytes, bytearray)):
            raw_text = bytes(comment).decode("utf-8", errors="ignore").strip()
        elif isinstance(comment, str):
            raw_text = comment.strip()
        else:
            return
        if not raw_text:
            return
        findings.append(
            MetadataFinding(
                source="GIF_COMMENT",
                field="comment",
                value=_truncate(raw_text),
                is_ai_tag=_is_ai_tag("comment", raw_text),
            )
        )
