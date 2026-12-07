"""Web app. Start it with run.py (see there for local / LAN / public modes)."""
from __future__ import annotations

import logging
import pathlib
import re

from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import service
from .security import Guard, KeyStore, RateLimiter

STATIC = pathlib.Path(__file__).resolve().parent / "static"
STATIC_FILES = {"app.js": "text/javascript", "app.css": "text/css"}
RUN_ID = re.compile(r"^[0-9a-f]{12}$")
log = logging.getLogger("rain-nowcast")


def create_app(require_keys: bool, secure_cookie: bool = True) -> FastAPI:
    # no interactive docs or schema: nothing to explore for visitors
    app = FastAPI(title="Rain nowcast", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Guard, keys=KeyStore() if require_keys else None, limiter=RateLimiter(),
                       secure_cookie=secure_cookie)

    @app.on_event("startup")
    def start_engine():
        service.start_background()  # shared IMS forecast, computed in the background

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_, exc: StarletteHTTPException):
        return JSONResponse({"detail": exc.detail if exc.status_code < 500 else "Server error"},
                            status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def bad_input(_, __):
        return JSONResponse({"detail": "Invalid request"}, status_code=422)

    @app.exception_handler(Exception)
    async def crash(_, exc: Exception):
        log.exception("unhandled error: %s", exc)
        return JSONResponse({"detail": "Server error"}, status_code=500)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/static/{name}")
    def static(name: str):
        if name not in STATIC_FILES:  # fixed list: no path tricks possible
            raise HTTPException(404, "Not found")
        return FileResponse(STATIC / name, media_type=STATIC_FILES[name])

    @app.get("/api/nowcast")
    def nowcast(lat: float = Query(..., ge=-85, le=85), lon: float = Query(..., ge=-180, le=180)):
        try:
            return service.nowcast(lat, lon)
        except service.Busy:
            raise HTTPException(503, "The server is busy, try again in a minute.")
        except Exception as e:
            log.exception("nowcast failed for %.2f,%.2f: %s", lat, lon, e)  # details stay in the server log
            raise HTTPException(502, "Could not get radar data right now. Try again shortly.")

    @app.get("/api/frame/{run_id}/{i}.png")
    def frame(run_id: str, i: int):
        png = service.frame_png(run_id, i) if RUN_ID.match(run_id) else None
        if png is None:
            raise HTTPException(404, "Frame expired, refresh the forecast")
        return Response(png, media_type="image/png")

    return app
