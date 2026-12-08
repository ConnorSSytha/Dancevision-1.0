"""DanceVision FastAPI application.

Run (dev):  cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000
Everything binds to 127.0.0.1 by default: recordings and analysis never leave the machine.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import (
    analyses,
    comparisons,
    jobs,
    progress,
    projects,
    segmentations,
    settings,
    system,
    videos,
    ws,
)
from app.core.config import APP_VERSION, get_settings
from app.core.errors import AppError
from app.database.session import init_db
from app.services.job_handlers import register_all
from app.services.jobs import get_job_manager
from app.vision.registry import get_registry

log = logging.getLogger("dancevision")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    # Quiet noisy third-party loggers.
    for noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _run_startup_hooks() -> None:
    """Hardware detection + model validation (non-blocking; modules may be absent)."""
    cfg = get_settings()
    try:
        hardware = importlib.import_module("app.core.hardware")
        hardware.start_background_detection()
    except Exception:  # noqa: BLE001
        log.exception("hardware detection could not start")
    manager = get_job_manager()
    if cfg.validate_hardware_on_startup and manager.has_handler("validate_models"):
        try:
            manager.submit("validate_models", {"reason": "startup"}, message="Validating models")
        except Exception:  # noqa: BLE001
            log.exception("could not queue startup validation")


def create_app() -> FastAPI:
    cfg = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _configure_logging(cfg.log_level)
        cfg.ensure_dirs()
        init_db()
        manager = get_job_manager()
        manager.bus.bind_loop(asyncio.get_running_loop())
        errors = register_all(manager)
        for module, err in errors.items():
            log.error("job handlers unavailable from %s: %s", module, err)
        manager.start()
        try:  # videos stuck in 'processing' without a live job (crash mid-upload) -> failed + retry
            importlib.import_module("app.services.ingest").reconcile_on_startup()
        except Exception:  # noqa: BLE001
            log.exception("startup reconciliation failed")
        get_registry()  # register backends (lazy model loading happens later)
        _run_startup_hooks()
        log.info("DanceVision %s ready — data dir %s", APP_VERSION, cfg.data_dir)
        try:
            yield
        finally:
            manager.stop()
            get_registry().unload_all()

    app = FastAPI(
        title="DanceVision API",
        version=APP_VERSION,
        description="Local-first choreography learning and motion analysis.",
        lifespan=lifespan,
        # Reject oversized uploads early (413); multipart files spool to disk, never to memory.
        max_body_size=cfg.max_upload_mb * 1024 * 1024 + 16 * 1024 * 1024,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    # ------------------------------------------------------------------ errors
    @app.exception_handler(AppError)
    async def _app_error(_req: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_req: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x not in ("body", "query"))
        msg = f"Invalid {loc}: {first.get('msg')}" if loc else str(first.get("msg", "Invalid request"))
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": msg,
                    "hint": None,
                    "details": {"errors": [{k: str(v) for k, v in e.items()} for e in errors]},
                }
            },
        )

    @app.exception_handler(NotImplementedError)
    async def _not_implemented(_req: Request, _exc: NotImplementedError) -> JSONResponse:
        return JSONResponse(
            status_code=501,
            content={
                "error": {
                    "code": "not_implemented",
                    "message": "This endpoint is not implemented yet.",
                    "hint": None,
                    "details": {},
                }
            },
        )

    @app.exception_handler(Exception)
    async def _unexpected(_req: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": f"Unexpected error: {type(exc).__name__}: {exc}",
                    "hint": "See the backend log for details. Retrying may help.",
                    "details": {},
                }
            },
        )

    # ------------------------------------------------------------------ routes
    for module in (
        system,
        settings,
        projects,
        videos,
        analyses,
        segmentations,
        comparisons,
        progress,
        jobs,
        ws,
    ):
        app.include_router(module.router)

    _mount_frontend(app, cfg.frontend_dist)
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built SPA (frontend/dist) when present: `npm run build` then open :8000."""
    index = dist / "index.html"
    if not index.is_file():
        return
    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise AppError("Not found", status_code=404, code="not_found")
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist.resolve())):
            return FileResponse(candidate)
        return FileResponse(index)


app = create_app()
