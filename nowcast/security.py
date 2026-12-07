"""Access control and abuse protection for running the app on the internet.

- One shared access key for everyone (link: /?key=...). The server keeps only its SHA-256
  hash (secrets/keys.json). Opening the link stores the key in a Secure, HttpOnly cookie
  and redirects to a clean URL, so the key leaves the address bar.
- Brute-force protection: every wrong key counts, whether it comes in the link or the
  cookie. Per address: 5 wrong keys -> locked out for an hour. Across all addresses:
  30 wrong keys in an hour -> only addresses that already logged in recently are
  checked, so a spread-out attack can't keep guessing while existing users keep working.
  Each wrong key also costs the sender a 1-second delay.
- Rate limits per address, and a cap on concurrent forecast calculations (CPU heavy).
- Security headers (CSP, origin-only referrer, no framing) on every response.
- Access log that never prints keys or queries.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import pathlib
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

ROOT = pathlib.Path(__file__).resolve().parent.parent
KEYS_FILE = ROOT / "secrets" / "keys.json"
COOKIE = "rn_key"
COOKIE_DAYS = 30
TRUSTED_HOURS = 24  # addresses that logged in this recently stay allowed during a global lockout
WRONG_KEY_DELAY_S = 1.0

log = logging.getLogger("rain-nowcast")

CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' https://unpkg.com",
    "style-src 'self' https://unpkg.com 'unsafe-inline'",  # Leaflet positions map layers with inline styles
    "img-src 'self' data: https://tile.openstreetmap.org https://unpkg.com",
    "connect-src 'self'",
    "font-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
])
HEADERS = {
    "Content-Security-Policy": CSP,
    # other sites see only our origin (OpenStreetMap's tile policy requires a Referer);
    # paths and queries are never sent, and the key is gone from the URL before the page loads
    "Referrer-Policy": "strict-origin",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "geolocation=(self), camera=(), microphone=(), payment=(), usb=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cache-Control": "no-store",
}

DENIED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Private test</title>
<style>body{font:16px system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;
background:#111418;color:#e8eaed}main{max-width:340px;padding:24px}</style></head>
<body><main><h1>Private test</h1><p>This app is in private testing. Open it with the link you were sent.</p></main></body></html>"""

LOCKED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Try later</title>
<style>body{font:16px system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;
background:#111418;color:#e8eaed}main{max-width:340px;padding:24px}</style></head>
<body><main><h1>Too many requests</h1><p>Please wait a minute and try again.</p></main></body></html>"""


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyStore:
    """The one shared access key (only its hash is stored)."""

    def __init__(self, path: pathlib.Path = KEYS_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._mtime = None
        self._hash: str | None = None

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text())
        return data if "hash" in data else {}  # older per-tester files are ignored

    def _refresh(self):
        # re-read when the file changes, so a new key works without a restart
        m = self.path.stat().st_mtime if self.path.exists() else None
        if m != self._mtime:
            self._hash = self._read().get("hash")
            self._mtime = m

    def valid(self, key: str | None) -> bool:
        if not key or len(key) > 100:
            return False
        with self._lock:
            self._refresh()
            return self._hash is not None and secrets.compare_digest(self._hash, _hash(key))

    def new_key(self) -> str:
        """Create (or replace) the shared key. The old key stops working immediately."""
        key = secrets.token_urlsafe(24)  # 192 random bits
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"hash": _hash(key), "created": time.strftime("%Y-%m-%d %H:%M")},
                                            indent=2))
        return key

    def info(self) -> dict:
        return self._read()


class RateLimiter:
    """Sliding-window counters per (client, bucket)."""

    # Logged-in traffic gets generous limits: a whole household (or a chat app fetching link
    # previews) can share one address. Traffic without a valid key gets tight limits.
    LIMITS = {  # bucket: (requests, seconds)
        "nowcast": (60, 60),
        "frame": (3000, 60),   # a forecast has ~150 map frames
        "page": (600, 60),
        "anon": (60, 60),               # requests without any key
        "bad_key": (5, 3600),           # wrong keys from one address
        "bad_key_global": (30, 3600),   # wrong keys from all addresses together
    }

    def __init__(self):
        self._hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str, bucket: str, record: bool = True) -> bool:
        """True if under the limit. record=False only checks, without counting a hit."""
        limit, window = self.LIMITS[bucket]
        now = time.monotonic()
        with self._lock:
            q = self._hits[(client, bucket)]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            if record:
                q.append(now)
            if len(self._hits) > 10000:  # drop idle clients
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 3600]:
                    del self._hits[k]
            return True


def _bucket(path: str) -> str:
    if path.startswith("/api/frame/"):
        return "frame"
    if path.startswith("/api/nowcast"):
        return "nowcast"
    return "page"


class Guard(BaseHTTPMiddleware):
    def __init__(self, app, keys: KeyStore | None, limiter: RateLimiter, secure_cookie: bool):
        super().__init__(app)
        self.keys = keys  # None = no access control (localhost only)
        self.limiter = limiter
        self.secure_cookie = secure_cookie
        self._trusted: dict[str, float] = {}  # address -> last successful login

    def _may_try(self, client: str) -> bool:
        """Whether a key from this address is checked at all right now."""
        if not self.limiter.allow(client, "bad_key", record=False):
            return False  # this address guessed wrong too often
        if self.limiter.allow("*", "bad_key_global", record=False):
            return True
        # global lockout: only addresses that logged in recently
        return time.time() - self._trusted.get(client, 0) < TRUSTED_HOURS * 3600

    def _wrong(self, client: str):
        self.limiter.allow(client, "bad_key")
        if not self.limiter.allow("*", "bad_key_global"):
            log.warning("global wrong-key limit reached; only recently logged-in addresses are checked")
        log.warning("wrong key from %s", client)

    def _trust(self, client: str):
        self._trusted[client] = time.time()
        if len(self._trusted) > 5000:
            cutoff = time.time() - TRUSTED_HOURS * 3600
            self._trusted = {k: v for k, v in self._trusted.items() if v > cutoff}

    async def _check(self, client: str, key: str) -> str:
        """'ok', 'wrong' or 'locked'."""
        if not self._may_try(client):
            return "locked"
        if self.keys.valid(key):
            self._trust(client)
            return "ok"
        self._wrong(client)
        await asyncio.sleep(WRONG_KEY_DELAY_S)
        return "wrong"

    async def dispatch(self, request: Request, call_next):
        start = time.monotonic()
        client = request.client.host if request.client else "?"
        path = request.url.path
        authed = "-"
        is_api = path.startswith("/api/")

        def too_many() -> Response:
            return (JSONResponse({"detail": "Too many requests, slow down."}, status_code=429,
                                 headers={"Retry-After": "60"})
                    if is_api else HTMLResponse(LOCKED_PAGE, status_code=429, headers={"Retry-After": "60"}))

        if request.method not in ("GET", "HEAD"):
            resp: Response = Response(status_code=405)
        elif self.keys is None:
            resp = too_many() if not self.limiter.allow(client, _bucket(path)) else await call_next(request)
        else:
            url_key = request.query_params.get("key")
            cookie_key = request.cookies.get(COOKIE)
            key = url_key if url_key is not None else cookie_key
            if key is None:  # plain visitor without a key: not a guess, but tightly limited
                if not self.limiter.allow(client, "anon"):
                    resp = too_many()
                else:
                    resp = (JSONResponse({"detail": "Not authorized. Open your link again."}, status_code=401)
                            if is_api else HTMLResponse(DENIED_PAGE, status_code=401))
            else:
                result = await self._check(client, key)
                if result == "locked":
                    resp = (JSONResponse({"detail": "Too many attempts, try later."}, status_code=429)
                            if is_api else HTMLResponse(LOCKED_PAGE, status_code=429))
                elif result == "wrong":
                    resp = (JSONResponse({"detail": "Not authorized. Open your link again."}, status_code=401)
                            if is_api else HTMLResponse(DENIED_PAGE, status_code=403))
                    if cookie_key is not None and url_key is None:
                        resp.delete_cookie(COOKIE, path="/")  # stale key (e.g. after a key change)
                elif url_key is not None:
                    # the link: remember the key in a cookie, then drop it from the URL
                    authed = "key"
                    rest = "&".join(f"{k}={v}" for k, v in request.query_params.multi_items() if k != "key")
                    resp = RedirectResponse(path + (f"?{rest}" if rest else ""), status_code=303)
                    resp.set_cookie(COOKIE, url_key, max_age=COOKIE_DAYS * 86400, httponly=True,
                                    # Lax: also sent when the link is opened from another app (a chat);
                                    # Strict would hide it until a reload. The app is GET-only, so no CSRF risk.
                                    secure=self.secure_cookie, samesite="lax", path="/")
                else:
                    authed = "key"
                    resp = too_many() if not self.limiter.allow(client, _bucket(path)) else await call_next(request)

        for k, v in HEADERS.items():
            if k == "Cache-Control" and path.startswith("/api/frame/"):
                continue  # frames are immutable and private; the route sets its own caching
            resp.headers.setdefault(k, v)
        if path.startswith("/api/frame/") and resp.status_code == 200:
            resp.headers["Cache-Control"] = "private, max-age=3600"
        # access log without query strings (they can hold the key or the user's position)
        log.info("%s %s %s %s %d %.0fms", client, authed, request.method, path, resp.status_code,
                 (time.monotonic() - start) * 1000)
        return resp
