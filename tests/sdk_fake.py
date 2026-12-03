"""A fake Anthropic client for tests that still enforces the real SDK's signatures.

A plain MagicMock accepts any keyword, which once hid a call using a parameter the
SDK had removed. `create_autospec` copies the real method signatures, so a call with
an unknown or missing argument raises TypeError, while return values stay settable:

    client = fake_client()
    client.messages.create.return_value = ...
"""

import json
from unittest.mock import create_autospec

import anthropic
import httpx2
from anthropic import DefaultHttpxClient


def fake_client():
    return create_autospec(anthropic.Anthropic(api_key="test-key"), instance=True)


def api_message(id_, content, stop_reason, model="claude-sonnet-5-5"):
    """A Messages API response body, as the server would send it."""
    return {
        "id": id_,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def tool_use(id_, name, **tool_input):
    return {"type": "tool_use", "id": id_, "name": name, "input": tool_input}


def offline_client(replies):
    """A *real* Anthropic client whose HTTP layer replays `replies` in order.

    Returns (client, sent): `sent` collects each request body, so tests can check
    what the SDK actually sent (e.g. the tool_result blocks the Tool Runner built).
    """
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=replies[len(sent) - 1])

    http = DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="test-key", http_client=http, max_retries=0), sent
