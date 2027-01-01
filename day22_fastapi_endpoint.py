"""Day 22 — A FastAPI endpoint around a prompt.

Day 21 shipped a CLI; today the same prompts go behind HTTP, so any program in
any language can use them. Two endpoints wrap earlier days:

    POST /v1/summarise   {"ad": "..."} -> {"summary": "...", "usage": {...}, "cost_usd": ...}
    POST /v1/listing     {"ad": "..."} -> Day 06's CarListing as JSON, plus warnings
    GET  /healthz        -> {"status": "ok"}  (no API call: for load balancers)

What turns a prompt into a service:

- **Validated input**: Pydantic request models with length limits. Oversized or
  malformed bodies get a 422 before a single token is paid for.
- **Upstream errors mapped to honest status codes**: Claude rate-limiting us is
  a 429 for our caller too (with `Retry-After` passed on); Claude being down or
  overloaded is a 503; our own bad API key is a 500 that says "misconfigured"
  without leaking anything. A refusal or a cut-off answer is a 422, not a 200
  carrying a half-answer.
- **Our own auth**: if `APP_API_KEY` is set, requests need a matching
  `X-API-Key` header, compared in constant time.
- **Dependency injection**: the Anthropic client comes from a factory, so tests
  swap in a fake and the whole app runs in-process with no network.

Usage:
    python day22_fastapi_endpoint.py            # demo: one in-process request
    python day22_fastapi_endpoint.py --serve    # http://127.0.0.1:8000 (docs at /docs)
"""

import hmac
import logging
import os
import sys
import threading
from collections.abc import Callable
from typing import Annotated, Any

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import common
from common import DEFAULT_MODEL, response_text
from day06_structured_output import CarListing, check_listing, extract_listing
from day19_regression_evals import PROMPTS, summarise_reply
from pricing import usage_cost

log = logging.getLogger("ai_master.api")

MAX_AD_CHARS = 8000  # a long ad is ~1,500 words; anything bigger is a mistake or abuse
SAMPLE_AD = "2018 Honda Civic EX, 92,000 km, one owner, new tires. Asking $17,500 OBO."


class AdRequest(BaseModel):
    # Strip first so the length limits apply to real text: 10 spaces isn't an ad.
    model_config = ConfigDict(str_strip_whitespace=True)

    ad: str = Field(min_length=10, max_length=MAX_AD_CHARS, description="The ad's text")


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    # cost_usd includes cache tokens, so show them too, or the cost can't be checked.
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


class SummaryResponse(BaseModel):
    summary: str
    model: str
    usage: Usage
    cost_usd: float


class ListingResponse(BaseModel):
    listing: CarListing
    warnings: list[str]


class Upstream(Exception):
    """An Anthropic API failure, translated into what our caller should see."""

    def __init__(self, status: int, detail: str, headers: dict[str, str] | None = None):
        self.status, self.detail, self.headers = status, detail, headers or {}


def translate(exc: anthropic.APIError) -> Upstream:
    """Map an Anthropic error to our status code. Never echo upstream bodies or keys."""
    if isinstance(exc, anthropic.RateLimitError):
        retry_after = exc.response.headers.get("retry-after")
        return Upstream(
            429, "Upstream rate limit; retry later.", {"Retry-After": retry_after or "5"}
        )
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return Upstream(500, "Server misconfigured.")  # our key is wrong: not the caller's fault
    if isinstance(exc, anthropic.APIConnectionError | anthropic.InternalServerError):
        return Upstream(503, "Model service unavailable; retry later.", {"Retry-After": "5"})
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return Upstream(503, "Model service unavailable; retry later.", {"Retry-After": "5"})
    return Upstream(502, "Upstream request failed.")


ClientFactory = Callable[[], anthropic.Anthropic]


def create_app(client_factory: ClientFactory | None = None, api_key: str | None = None) -> FastAPI:
    """Build the app. `api_key=None` reads APP_API_KEY from the environment (unset = no auth)."""
    app = FastAPI(title="ai-master listing service", version="0.22.0")
    expected_key = api_key if api_key is not None else os.environ.get("APP_API_KEY", "")
    factory = client_factory or (lambda: common.make_client())

    clients: list[anthropic.Anthropic] = []  # at most one, built on first use
    lock = threading.Lock()  # endpoints are sync, so requests run on several threads

    def get_client() -> anthropic.Anthropic:
        # One client for the app's lifetime: it holds the HTTP connection pool, so a
        # client per request would pay a fresh TLS handshake on every call.
        with lock:
            if not clients:
                try:
                    clients.append(factory())
                except SystemExit as exc:  # make_client exits when the key is missing:
                    # fine for a script, but in a server it can take the process down.
                    # The caller sees a bland 500; the operator needs the real reason.
                    log.error("cannot build model client", extra={"reason": str(exc.code)})
                    raise Upstream(500, "Server misconfigured.") from exc
            return clients[0]

    def check_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if expected_key and not hmac.compare_digest(
            (x_api_key or "").encode(), expected_key.encode()
        ):
            raise HTTPException(401, "Missing or invalid X-API-Key.")

    def client_provider() -> ClientFactory:
        # Hand endpoints a factory, not a client: it's only called once the body has
        # been validated, so a bad request is a 422 even when the server key is missing.
        return get_client

    Client = Annotated[ClientFactory, Depends(client_provider)]
    auth = [Depends(check_key)]
    # Later days add routes to this same app and need the same key check and client.
    app.state.check_key, app.state.get_client = check_key, get_client

    @app.exception_handler(Upstream)
    def upstream_error(_: Request, exc: Upstream) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status, headers=exc.headers)

    @app.exception_handler(anthropic.APIError)
    def api_error(request: Request, exc: anthropic.APIError) -> JSONResponse:
        translated = translate(exc)
        # Log what the caller doesn't see: the upstream status and Anthropic's request
        # id (quote it to support). Not the message body, which can echo input.
        log.log(
            logging.ERROR if translated.status == 500 else logging.WARNING,
            "upstream error",
            extra={
                "error": type(exc).__name__,
                "upstream_status": getattr(exc, "status_code", None),
                "upstream_request_id": getattr(exc, "request_id", None),
                "status": translated.status,
            },
        )
        return upstream_error(request, translated)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/summarise", dependencies=auth)
    def summarise(body: AdRequest, client: Client) -> SummaryResponse:
        reply = summarise_reply(client(), PROMPTS["v2"], body.ad)
        if warning := common.stop_warning(reply.stop_reason):
            raise HTTPException(422, warning)
        if not (summary := response_text(reply).strip()):  # e.g. only a thinking block
            raise Upstream(502, "Model returned an empty summary.")
        return SummaryResponse(
            summary=summary,
            model=DEFAULT_MODEL,
            usage=Usage(
                input_tokens=reply.usage.input_tokens,
                output_tokens=reply.usage.output_tokens,
                cache_write_tokens=getattr(reply.usage, "cache_creation_input_tokens", None) or 0,
                cache_read_tokens=getattr(reply.usage, "cache_read_input_tokens", None) or 0,
            ),
            cost_usd=round(usage_cost(DEFAULT_MODEL, reply.usage), 6),
        )

    @app.post("/v1/listing", dependencies=auth)
    def listing(body: AdRequest, client: Client) -> ListingResponse:
        try:
            parsed = extract_listing(client(), body.ad)
        except ValueError as exc:  # refusal or cut-off: nothing was parsed
            raise HTTPException(422, str(exc)) from exc
        return ListingResponse(listing=parsed, warnings=check_listing(parsed))

    return app


def demo(client_factory: ClientFactory | None = None) -> dict[str, Any]:
    """One request through the whole app, in-process: no server, no port."""
    from fastapi.testclient import TestClient

    with TestClient(create_app(client_factory, api_key="")) as http:
        response = http.post("/v1/summarise", json={"ad": SAMPLE_AD})
    return {"status": response.status_code, "body": response.json()}


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        import uvicorn

        uvicorn.run(create_app(), host="127.0.0.1", port=8000)
    else:
        result = demo()
        print(f"POST /v1/summarise -> {result['status']}")
        print(result["body"])
