# Day 22 — A FastAPI endpoint around a prompt

**Script:** `day22_fastapi_endpoint.py` · **New deps:** `fastapi`, `uvicorn`

## Endpoints
| method | path | does | model call? |
|---|---|---|---|
| `GET` | `/healthz` | liveness for load balancers | no |
| `POST` | `/v1/summarise` | Day 19's v2 prompt: one-line ad summary, usage and cost | yes |
| `POST` | `/v1/listing` | Day 06's extraction: `CarListing` JSON plus rule warnings | yes |

```bash
python day22_fastapi_endpoint.py --serve        # docs at http://127.0.0.1:8000/docs
curl -s localhost:8000/v1/summarise -H 'content-type: application/json' \
     -d '{"ad": "2018 Honda Civic EX, 92,000 km, asking $17,500"}'
```
Without `--serve`, the script sends one request through the app in-process and prints the response.

## Status codes are part of the API
| situation | status | why |
|---|---|---|
| body missing, wrong type, under 10 or over 8,000 chars | 422 | rejected before any tokens are paid for |
| `APP_API_KEY` set and `X-API-Key` missing or wrong | 401 | compared with `hmac.compare_digest` (constant time) |
| answer cut off (`max_tokens`) or refused | 422 | never a 200 carrying half an answer |
| Claude rate-limits us | 429 + `Retry-After` | upstream's value passed on (default 5 s) |
| Claude down, overloaded (529) or unreachable | 503 + `Retry-After` | the caller should retry |
| our Anthropic key missing or rejected | 500 "Server misconfigured." | not the caller's fault, and nothing about the key leaks |
| model ends its turn with no text | 502 | an empty 200 looks like a real answer |
| any other upstream 4xx | 502 | upstream error bodies are never echoed |

## Bugs the tests and a real server run caught
- `make_client()` raises `SystemExit` when the key is missing. Fine in a script, but in a server a `SystemExit` from a worker thread can stop the whole process. The client dependency now turns it into a 500.
- With the key missing, even an invalid body got a 500: FastAPI resolved the client dependency before validating the body. Endpoints now receive a client **factory** and call it only after validation, so a bad body is always a 422.

## Design notes
- `create_app(client_factory, api_key)` is an app factory: tests build the app with a fake client and run it through `TestClient` with no network and no port.
- One Anthropic client is built on first use and shared, since it holds the connection pool. A failed build isn't cached.
- Request text is stripped before the length limits apply, so whitespace-only ads get a 422.
- Endpoints are plain `def`, so FastAPI runs them in a thread pool and the synchronous Anthropic client doesn't block the event loop.

## Takeaways
- Map upstream failures to status codes your callers can act on: retry (429/503), fix the request (422), or page someone (500).
- Validate before you pay, and make sure validation really runs first.
- Never forward upstream error text; it can contain keys, request IDs or internals.

**Next:** Day 23 adds `POST /v1/summarise/stream` to this same app, streaming the summary as Server-Sent Events ([notes](day23.md)).
