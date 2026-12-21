from __future__ import annotations

import asyncio
import email.utils
import hmac
import logging
import math
import os
import random
import sys
import time

from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Final

from aiohttp import (
    ClientError,
    ClientSession,
    ClientTimeout,
    TCPConnector,
    web,
)
from multidict import CIMultiDict

try:
    import uvloop

    if sys.platform != "win32":
        uvloop.install()
except ImportError:
    pass


def env_int(name: str, default: int, minimum: int = 1) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def env_float(name: str, default: float, minimum: float = 0.0) -> float:
    value = float(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


UPSTREAM_BASE_URL: Final = os.getenv(
    "NVIDIA_BASE_URL",
    "https://integrate.api.nvidia.com/v1",
).rstrip("/")
ON_RENDER: Final = bool(os.getenv("RENDER"))
HOST: Final = os.getenv("HOST", "0.0.0.0" if ON_RENDER else "127.0.0.1")
PORT: Final = env_int("PORT", 8765)
RPM_PER_KEY: Final = env_int("RPM_PER_KEY", 40)
WINDOW_SECONDS: Final = 60.0
MAX_CONCURRENCY: Final = env_int("MAX_CONCURRENCY", 64)
MAX_QUEUE_WAIT: Final = env_float("MAX_QUEUE_WAIT", 10.0)
MAX_BODY_BYTES: Final = env_int("MAX_BODY_BYTES", 20 * 1024 * 1024)
MAX_RETRIES: Final = env_int("MAX_RETRIES", 3, 0)
CONNECT_TIMEOUT: Final = env_float("CONNECT_TIMEOUT", 15.0)
SOCK_CONNECT_TIMEOUT: Final = env_float("SOCK_CONNECT_TIMEOUT", 10.0)
SOCK_READ_TIMEOUT: Final = env_float("SOCK_READ_TIMEOUT", 300.0)
KEEPALIVE_TIMEOUT: Final = env_float("KEEPALIVE_TIMEOUT", 90.0)
MAX_BACKOFF: Final = env_float("MAX_BACKOFF", 30.0)
AUTH_ERROR_COOLDOWN: Final = env_float("AUTH_ERROR_COOLDOWN", 60.0)
PROXY_AUTH_TOKEN: Final = os.getenv("PROXY_AUTH_TOKEN", "").strip()
ALLOW_UNAUTHENTICATED: Final = env_bool("ALLOW_UNAUTHENTICATED", False)
LOG_LEVEL: Final = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("nim-router")

HOP_BY_HOP_HEADERS: Final = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
})
REQUEST_BLOCKED_HEADERS: Final = frozenset({
    *HOP_BY_HOP_HEADERS,
    "host",
    "content-length",
    "authorization",
    "cookie",
    "x-api-key",
    "x-real-ip",
    "forwarded",
})
BLOCKED_REQUEST_PREFIXES: Final = ("x-forwarded-", "cf-", "render-")
RESPONSE_BLOCKED_HEADERS: Final = frozenset({*HOP_BY_HOP_HEADERS})
SAFE_RETRY_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
LOOPBACK_HOSTS: Final = frozenset({"127.0.0.1", "localhost", "::1"})


class AdmissionRejected(Exception):
    pass


def parse_retry_after(value: str | None, fallback: float) -> float:
    if not value:
        return fallback
    try:
        delay = float(value)
        if not math.isfinite(delay):
            return fallback
        return min(MAX_BACKOFF, max(0.05, delay))
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        delay = (parsed - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delay):
            return fallback
        return min(MAX_BACKOFF, max(0.05, delay))
    except (TypeError, ValueError, OverflowError):
        return fallback


def retry_delay(attempt: int) -> float:
    return random.uniform(0.05, min(MAX_BACKOFF, 0.5 * (2 ** attempt)))


def normalize_path(path: str) -> str:
    if path == "/v1":
        return "/"
    if path.startswith("/v1/"):
        return path[3:]
    return path


def connection_tokens(headers: Any) -> set[str]:
    result: set[str] = set()
    for value in headers.getall("Connection", []):
        result.update(item.strip().lower() for item in value.split(",") if item.strip())
    return result


def parse_keys(raw: str) -> list[str]:
    normalized = raw.replace("\r", ",").replace("\n", ",")
    return list(dict.fromkeys(k.strip() for k in normalized.split(",") if k.strip()))


async def drain_response(upstream: Any) -> None:
    try:
        await asyncio.wait_for(upstream.read(), timeout=2.0)
    except (ClientError, asyncio.TimeoutError):
        pass


@dataclass(slots=True)
class KeyBucket:
    index: int
    key: str
    timestamps: deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0
    failures: int = 0
    successes: int = 0

    def prune(self, now: float) -> None:
        while self.timestamps and now - self.timestamps[0] >= WINDOW_SECONDS:
            self.timestamps.popleft()

    def reserve(self, now: float) -> None:
        self.timestamps.append(now)

    def wait_time(self, now: float) -> float:
        cooldown_wait = max(0.0, self.cooldown_until - now)
        if len(self.timestamps) < RPM_PER_KEY:
            return cooldown_wait
        return max(cooldown_wait, WINDOW_SECONDS - (now - self.timestamps[0]) + 0.01)


class KeyRouter:
    def __init__(self, keys: list[str]) -> None:
        self.buckets = [KeyBucket(index, key) for index, key in enumerate(keys)]
        self._lock = asyncio.Lock()
        self._cursor = 0
        self._closing = asyncio.Event()

    def close(self) -> None:
        self._closing.set()

    async def acquire(self) -> KeyBucket:
        count = len(self.buckets)
        while True:
            if self._closing.is_set():
                raise AdmissionRejected
            async with self._lock:
                if self._closing.is_set():
                    raise AdmissionRejected
                now = time.monotonic()
                available: list[tuple[int, KeyBucket]] = []
                for bucket in self.buckets:
                    bucket.prune(now)
                    if now >= bucket.cooldown_until and len(bucket.timestamps) < RPM_PER_KEY:
                        available.append((len(bucket.timestamps), bucket))
                if available:
                    _, bucket = min(
                        available,
                        key=lambda item: (item[0], (item[1].index - self._cursor) % count),
                    )
                    bucket.reserve(now)
                    self._cursor = (bucket.index + 1) % count
                    return bucket
                shortest_wait = min(bucket.wait_time(now) for bucket in self.buckets)
            try:
                await asyncio.wait_for(
                    self._closing.wait(),
                    timeout=max(0.015, shortest_wait),
                )
                raise AdmissionRejected
            except asyncio.TimeoutError:
                pass

    async def mark_cooldown(self, bucket: KeyBucket, delay: float) -> None:
        async with self._lock:
            bucket.cooldown_until = max(bucket.cooldown_until, time.monotonic() + delay)
            bucket.failures += 1

    async def mark_success(self, bucket: KeyBucket) -> None:
        async with self._lock:
            bucket.successes += 1
            bucket.failures = max(0, bucket.failures - 1)

    async def health(self) -> dict[str, Any]:
        async with self._lock:
            now = time.monotonic()
            keys_info: list[dict[str, Any]] = []
            available_keys = 0
            for bucket in self.buckets:
                bucket.prune(now)
                load = len(bucket.timestamps)
                cooldown_remaining = max(0.0, bucket.cooldown_until - now)
                if cooldown_remaining == 0.0 and load < RPM_PER_KEY:
                    available_keys += 1
                keys_info.append({
                    "index": bucket.index,
                    "load": load,
                    "cooldown_remaining": round(cooldown_remaining, 2),
                    "successes": bucket.successes,
                    "failures": bucket.failures,
                })
            return {
                "key_count": len(self.buckets),
                "available_keys": available_keys,
                "total_rpm_limit": len(self.buckets) * RPM_PER_KEY,
                "keys": keys_info,
            }


@dataclass(slots=True)
class AppState:
    router: KeyRouter
    session: ClientSession
    semaphore: asyncio.Semaphore
    active_requests: int = 0
    total_requests: int = 0
    total_errors: int = 0
    closing: bool = False


def authorized(request: web.Request) -> bool:
    if not PROXY_AUTH_TOKEN:
        return True
    supplied = request.headers.get("Authorization", "").encode("utf-8")
    expected = f"Bearer {PROXY_AUTH_TOKEN}".encode("utf-8")
    return hmac.compare_digest(supplied, expected)


def build_request_headers(request: web.Request, api_key: str) -> CIMultiDict[str]:
    headers: CIMultiDict[str] = CIMultiDict()
    blocked = REQUEST_BLOCKED_HEADERS | connection_tokens(request.headers)
    for name, value in request.headers.items():
        lower = name.lower()
        if lower in blocked or lower.startswith(BLOCKED_REQUEST_PREFIXES):
            continue
        headers.add(name, value)
    headers["Authorization"] = f"Bearer {api_key}"
    return headers


def build_response_headers(upstream: Any) -> CIMultiDict[str]:
    headers: CIMultiDict[str] = CIMultiDict()
    blocked = RESPONSE_BLOCKED_HEADERS | connection_tokens(upstream.headers)
    for name, value in upstream.headers.items():
        if name.lower() in blocked:
            continue
        headers.add(name, value)
    if (
        "text/event-stream" in headers.get("Content-Type", "").lower()
        and "X-Accel-Buffering" not in headers
    ):
        headers["X-Accel-Buffering"] = "no"
    return headers


@asynccontextmanager
async def admitted(state: AppState) -> AsyncIterator[None]:
    if state.closing:
        raise AdmissionRejected
    try:
        await asyncio.wait_for(state.semaphore.acquire(), timeout=MAX_QUEUE_WAIT)
    except asyncio.TimeoutError:
        raise AdmissionRejected from None
    if state.closing:
        state.semaphore.release()
        raise AdmissionRejected
    state.active_requests += 1
    state.total_requests += 1
    try:
        yield
    finally:
        state.active_requests -= 1
        state.semaphore.release()


async def health_handler(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    payload: dict[str, Any] = {
        "status": "shutting_down" if state.closing else "ok",
    }
    if authorized(request):
        payload.update({
            "active_requests": state.active_requests,
            "total_requests": state.total_requests,
            "total_errors": state.total_errors,
            **await state.router.health(),
        })
    return web.json_response(payload)


async def ready_handler(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    if state.closing:
        return web.Response(status=503)
    return web.json_response({"ready": True})


async def proxy_handler(request: web.Request) -> web.StreamResponse:
    state: AppState = request.app["state"]
    if not authorized(request):
        return web.Response(status=401, text="Unauthorized")

    prepared = False
    try:
        async with admitted(state):
            body = await request.read()
            path = normalize_path(request.path)
            query = f"?{request.query_string}" if request.query_string else ""
            target_url = f"{UPSTREAM_BASE_URL}{path}{query}"
            method = request.method.upper()
            max_attempts = MAX_RETRIES + 1

            for attempt in range(max_attempts):
                bucket = await state.router.acquire()
                headers = build_request_headers(request, bucket.key)
                try:
                    async with state.session.request(
                        method=request.method,
                        url=target_url,
                        data=body if body else None,
                        headers=headers,
                        allow_redirects=False,
                    ) as upstream:
                        status = upstream.status
                        if status == 429:
                            delay = parse_retry_after(
                                upstream.headers.get("Retry-After"),
                                retry_delay(attempt),
                            )
                            await state.router.mark_cooldown(bucket, delay)
                            logger.warning(
                                "Key #%d rate-limited (429) | cooldown=%.2fs | attempt=%d/%d",
                                bucket.index,
                                delay,
                                attempt + 1,
                                max_attempts,
                            )
                            if attempt + 1 < max_attempts:
                                await drain_response(upstream)
                                continue
                        elif (
                            status == 401
                            and len(state.router.buckets) > 1
                            and attempt + 1 < max_attempts
                        ):
                            await state.router.mark_cooldown(bucket, AUTH_ERROR_COOLDOWN)
                            logger.warning(
                                "Key #%d rejected (401) | cooldown=%.0fs | attempt=%d/%d",
                                bucket.index,
                                AUTH_ERROR_COOLDOWN,
                                attempt + 1,
                                max_attempts,
                            )
                            await drain_response(upstream)
                            continue
                        elif (
                            status in (502, 503, 504)
                            and method in SAFE_RETRY_METHODS
                            and attempt + 1 < max_attempts
                        ):
                            delay = parse_retry_after(
                                upstream.headers.get("Retry-After"),
                                retry_delay(attempt),
                            )
                            await drain_response(upstream)
                            await asyncio.sleep(delay)
                            continue

                        response = web.StreamResponse(
                            status=status,
                            reason=upstream.reason,
                            headers=build_response_headers(upstream),
                        )
                        try:
                            await response.prepare(request)
                        except ConnectionResetError:
                            return response
                        prepared = True

                        try:
                            async for chunk in upstream.content.iter_any():
                                if not chunk:
                                    continue
                                try:
                                    await response.write(chunk)
                                except ConnectionResetError:
                                    return response
                            try:
                                await response.write_eof()
                            except ConnectionResetError:
                                return response
                        except (ClientError, ConnectionError, asyncio.TimeoutError):
                            logger.warning("Upstream stream interrupted; request will not be replayed")
                            state.total_errors += 1
                            raise

                        if status < 400:
                            await state.router.mark_success(bucket)
                        elif status == 429 or status >= 500:
                            state.total_errors += 1
                        return response
                except asyncio.CancelledError:
                    raise
                except asyncio.TimeoutError:
                    if method in SAFE_RETRY_METHODS and attempt + 1 < max_attempts:
                        await asyncio.sleep(retry_delay(attempt))
                        continue
                    state.total_errors += 1
                    return web.Response(status=504, text="Upstream timeout")
                except ClientError:
                    if method in SAFE_RETRY_METHODS and attempt + 1 < max_attempts:
                        await asyncio.sleep(retry_delay(attempt))
                        continue
                    state.total_errors += 1
                    return web.Response(status=502, text="Upstream connection failure")
                except Exception:
                    logger.exception("Unexpected proxy failure")
                    state.total_errors += 1
                    if not prepared:
                        return web.Response(status=502, text="Internal proxy error")
                    raise
    except AdmissionRejected:
        return web.Response(
            status=503,
            text="Router overloaded or shutting down",
            headers={"Retry-After": "2"},
        )
    except asyncio.CancelledError:
        raise
    except web.HTTPException:
        raise
    except Exception:
        logger.exception("Proxy request failed")
        state.total_errors += 1
        if not prepared:
            return web.Response(status=502, text="Internal proxy error")
        raise

    state.total_errors += 1
    return web.Response(status=429, text="Rate-limit retry budget exhausted")


async def on_startup(app: web.Application) -> None:
    if not PROXY_AUTH_TOKEN and (ON_RENDER or HOST not in LOOPBACK_HOSTS) and not ALLOW_UNAUTHENTICATED:
        raise RuntimeError("PROXY_AUTH_TOKEN is required when running on Render or a non-loopback HOST")

    raw_keys = os.getenv("NVIDIA_API_KEYS") or os.getenv("NVIDIA_API_KEY", "")
    keys = parse_keys(raw_keys)
    if not keys:
        raise RuntimeError("Set NVIDIA_API_KEYS or NVIDIA_API_KEY")

    timeout = ClientTimeout(
        total=None,
        connect=CONNECT_TIMEOUT,
        sock_connect=SOCK_CONNECT_TIMEOUT,
        sock_read=SOCK_READ_TIMEOUT,
    )
    connector = TCPConnector(
        limit=MAX_CONCURRENCY,
        limit_per_host=MAX_CONCURRENCY,
        keepalive_timeout=KEEPALIVE_TIMEOUT,
        ttl_dns_cache=300,
        enable_cleanup_closed=True,
    )
    session = ClientSession(
        connector=connector,
        timeout=timeout,
        auto_decompress=False,
        trust_env=False,
        raise_for_status=False,
    )
    app["state"] = AppState(
        router=KeyRouter(keys),
        session=session,
        semaphore=asyncio.Semaphore(MAX_CONCURRENCY),
    )
    logger.info(
        "NVIDIA NIM router started | host=%s:%d | keys=%d | rpm_per_key=%d | ceiling=%d | upstream=%s",
        HOST,
        PORT,
        len(keys),
        RPM_PER_KEY,
        len(keys) * RPM_PER_KEY,
        UPSTREAM_BASE_URL,
    )


async def on_shutdown(app: web.Application) -> None:
    state: AppState = app["state"]
    state.closing = True
    state.router.close()
    logger.info("Draining router | active_requests=%d", state.active_requests)


async def on_cleanup(app: web.Application) -> None:
    state: AppState = app["state"]
    state.closing = True
    state.router.close()
    await state.session.close()
    logger.info("NVIDIA NIM router stopped")


def create_app() -> web.Application:
    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app.router.add_get("/healthz", health_handler)
    app.router.add_get("/readyz", ready_handler)
    app.router.add_route("*", "/{tail:.*}", proxy_handler)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    web.run_app(
        create_app(),
        host=HOST,
        port=PORT,
        print=None,
        access_log=None,
        shutdown_timeout=30.0,
    )


if __name__ == "__main__":
    main()
