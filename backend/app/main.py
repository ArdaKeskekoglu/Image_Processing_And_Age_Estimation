"""FastAPI application entry point with hardened errors, non-blocking execution, and privacy headers (Phase 4 / P4-K1)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import AppSettings
from backend.app.registry import ModulesStatusResponse
from backend.app.services import AnalysisService
from backend.app.validators import ImageValidationError
from backend.schemas.analysis import (
    AnalysisResponse,
    ErrorCode,
    ErrorResponse,
    HealthResponse,
)

READ_CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB streaming read chunks
MULTIPART_OVERHEAD_ALLOWANCE_BYTES = 64 * 1024  # 64 KB buffer for multipart form headers
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _check_declared_content_length(request: Request, cfg: AppSettings) -> None:
    """Fast-fail obviously oversized uploads before streaming bytes into memory."""
    raw_len = request.headers.get("content-length")
    if not raw_len:
        return
    try:
        declared = int(raw_len.strip())
    except ValueError:
        return
    if declared > cfg.max_file_size_bytes + MULTIPART_OVERHEAD_ALLOWANCE_BYTES:
        raise ImageValidationError(
            status_code=413,
            error_code=ErrorCode.FILE_TOO_LARGE,
            message=f"Dosya boyutu {cfg.max_file_size_mb:g} MB sınırını aşıyor.",
            detail=f"content_length={declared}, max_bytes={cfg.max_file_size_bytes}",
        )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int, max_mb: float) -> bytes:
    """Read uploaded stream in bounded chunks so oversized payloads fail fast with HTTP 413."""
    chunks: list[bytes] = []
    total_read = 0
    try:
        while True:
            chunk = await upload.read(READ_CHUNK_SIZE_BYTES)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise ImageValidationError(
                    status_code=413,
                    error_code=ErrorCode.FILE_TOO_LARGE,
                    message=f"Dosya boyutu {max_mb:g} MB sınırını aşıyor.",
                    detail=f"received_bytes>{max_bytes}, max_bytes={max_bytes}",
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    return b"".join(chunks)


def _resolve_request_id(header_value: str | None) -> str:
    if header_value and SAFE_REQUEST_ID_RE.match(header_value.strip()):
        return header_value.strip()
    return uuid4().hex[:16]


def create_app(
    *,
    settings: AppSettings | None = None,
    analysis_service: AnalysisService | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application with injectable service dependencies."""
    cfg = settings or (analysis_service.settings if analysis_service is not None else AppSettings.from_env())
    service = analysis_service or AnalysisService.from_registry(settings=cfg)
    static_dir = frontend_dir or FRONTEND_DIR

    app = FastAPI(
        title="Görüntü İşleme, Görsel Doğrulama ve Yaş Tahmini API",
        version=cfg.app_version,
        description=(
            "Faz 4 entegrasyon sürümü: içerik tabanlı doğrulama (US-01), metadata/AI etiketi (US-04), "
            "merkezi modül yükleyici, zaman aşımı koruması ve izole çoklu servis orkestrasyonu."
        ),
    )

    @app.middleware("http")
    async def attach_security_and_request_headers(request: Request, call_next):
        request_id = _resolve_request_id(request.headers.get("X-Request-Id"))
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api/analyze"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ImageValidationError)
    async def handle_validation_error(_request: Request, exc: ImageValidationError) -> JSONResponse:
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code=ErrorCode.INVALID_IMAGE,
            message="Analiz için 'file' alanında geçerli bir görüntü dosyası gönderilmelidir.",
            detail="missing_or_invalid_multipart_file",
        )
        return JSONResponse(status_code=400, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        payload = ErrorResponse(
            error_code=ErrorCode.INTERNAL_ERROR,
            message="Beklenmeyen bir sistem hatası oluştu. Lütfen daha sonra tekrar deneyin.",
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def get_health() -> HealthResponse:
        return service.health()

    @app.get("/api/modules", response_model=ModulesStatusResponse, tags=["system"])
    async def get_modules() -> ModulesStatusResponse:
        return service.modules_status()

    @app.post(
        "/api/analyze",
        response_model=AnalysisResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["analysis"],
    )
    async def analyze_image(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
    ) -> AnalysisResponse:
        _check_declared_content_length(request, cfg)
        raw_bytes = await _read_upload_bounded(
            file,
            max_bytes=cfg.max_file_size_bytes,
            max_mb=cfg.max_file_size_mb,
        )
        result = await asyncio.to_thread(service.analyze, raw_bytes, file.filename)
        response.headers["X-Analysis-Id"] = result.analysis_id
        return result

    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    return app


app = create_app()
