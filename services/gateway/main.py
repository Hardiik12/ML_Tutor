"""API Gateway service (only service exposed publicly).

Enforces JWT + RBAC via shared/auth_dep/jwt_guard.py and reverse-proxies
/api/mod1 through /api/mod4 (plus /auth) over the private Docker network.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from shared.auth_dep.jwt_guard import TokenPayload, require_faculty, require_learner
from shared.contracts.mod1_schemas import HealthResponse

PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
_STRIP_INCOMING_IDENTITY_HEADERS = {"x-user-id", "x-user-role", "x-user-email"}


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _get_service_url(env_var: str, default: str) -> str:
    return os.getenv(env_var, default).rstrip("/")


def _get_timeout_seconds() -> float:
    return float(os.getenv("GATEWAY_PROXY_TIMEOUT_SECONDS", "30"))


app = FastAPI(title="ML Tutor — API Gateway", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Return consistent JSON bodies for 401/403 and other HTTP errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "detail": exc.detail},
        headers=getattr(exc, "headers", None),
    )


def _build_forward_headers(request: Request, user: TokenPayload | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        lower_key = key.lower()
        if lower_key in _HOP_BY_HOP_HEADERS or lower_key in _STRIP_INCOMING_IDENTITY_HEADERS:
            continue
        headers[key] = value

    if user is not None:
        headers["X-User-Id"] = user.sub
        headers["X-User-Role"] = user.role.value
        if user.email:
            headers["X-User-Email"] = user.email

    return headers


def _build_response_headers(upstream_headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v
        for k, v in upstream_headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }


def _upstream_error_response(status_code: int, upstream_resp: httpx.Response, service_name: str) -> JSONResponse:
    """Ensure upstream error responses are always returned as JSON."""
    content_type = upstream_resp.headers.get("content-type", "")
    if "application/json" in content_type.lower():
        try:
            body: Any = upstream_resp.json()
            return JSONResponse(status_code=status_code, content=body)
        except ValueError:
            pass

    detail = upstream_resp.text.strip() or f"Upstream service '{service_name}' returned {status_code}."
    return JSONResponse(
        status_code=status_code,
        content={"error": "upstream_error", "service": service_name, "detail": detail},
    )


async def proxy_request(
    *,
    request: Request,
    service_name: str,
    base_url: str,
    upstream_path: str,
    user: TokenPayload | None = None,
) -> Response:
    """Forward an incoming HTTP request to an internal service on ml_tutor_internal."""
    clean_path = upstream_path.lstrip("/")
    target_url = f"{base_url}/{clean_path}" if clean_path else base_url
    body = await request.body()
    headers = _build_forward_headers(request, user=user)
    timeout = httpx.Timeout(_get_timeout_seconds())

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            upstream_resp = await client.request(
                method=request.method,
                url=target_url,
                params=request.query_params,
                headers=headers,
                content=body if body else None,
            )
    except httpx.TimeoutException:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={
                "error": "gateway_timeout",
                "service": service_name,
                "detail": f"Upstream service '{service_name}' timed out.",
            },
        )
    except httpx.RequestError as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "error": "bad_gateway",
                "service": service_name,
                "detail": f"Failed to reach upstream service '{service_name}': {exc}",
            },
        )

    if upstream_resp.status_code >= 400:
        return _upstream_error_response(upstream_resp.status_code, upstream_resp, service_name)

    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        headers=_build_response_headers(upstream_resp.headers),
        media_type=upstream_resp.headers.get("content-type"),
    )


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="gateway", version="0.2.0")


@app.api_route("/auth/{path:path}", methods=PROXY_METHODS, tags=["auth"])
async def proxy_auth(path: str, request: Request) -> Response:
    base_url = _get_service_url("AUTH_SERVICE_URL", "http://auth:8001")
    return await proxy_request(
        request=request,
        service_name="auth",
        base_url=base_url,
        upstream_path=f"auth/{path}",
    )


@app.api_route("/api/mod1/{path:path}", methods=PROXY_METHODS, tags=["mod1"])
async def proxy_mod1(
    path: str,
    request: Request,
    user: TokenPayload = Depends(require_learner),
) -> Response:
    base_url = _get_service_url("MOD1_SERVICE_URL", "http://mod1_multimodal:8002")
    return await proxy_request(
        request=request,
        service_name="mod1_multimodal",
        base_url=base_url,
        upstream_path=path,
        user=user,
    )


@app.api_route("/api/mod2/{path:path}", methods=PROXY_METHODS, tags=["mod2"])
async def proxy_mod2(
    path: str,
    request: Request,
    user: TokenPayload = Depends(require_learner),
) -> Response:
    base_url = _get_service_url("MOD2_SERVICE_URL", "http://mod2_transformers:8003")
    return await proxy_request(
        request=request,
        service_name="mod2_transformers",
        base_url=base_url,
        upstream_path=path,
        user=user,
    )


@app.api_route("/api/mod3/{path:path}", methods=PROXY_METHODS, tags=["mod3"])
async def proxy_mod3(
    path: str,
    request: Request,
    user: TokenPayload = Depends(require_learner),
) -> Response:
    base_url = _get_service_url("MOD3_SERVICE_URL", "http://mod3_rag:8004")
    return await proxy_request(
        request=request,
        service_name="mod3_rag",
        base_url=base_url,
        upstream_path=path,
        user=user,
    )


@app.api_route("/api/mod4/{path:path}", methods=PROXY_METHODS, tags=["mod4"])
async def proxy_mod4(
    path: str,
    request: Request,
    user: TokenPayload = Depends(require_faculty),
) -> Response:
    base_url = _get_service_url("MOD4_SERVICE_URL", "http://mod4_finetune:8005")
    return await proxy_request(
        request=request,
        service_name="mod4_finetune",
        base_url=base_url,
        upstream_path=path,
        user=user,
    )
