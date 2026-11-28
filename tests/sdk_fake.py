"""A fake Anthropic client for tests that still enforces the real SDK's signatures.

A plain MagicMock accepts any keyword, which once hid a call using a parameter the
SDK had removed. `create_autospec` copies the real method signatures, so a call with
an unknown or missing argument raises TypeError, while return values stay settable:

    client = fake_client()
    client.messages.create.return_value = ...
"""

from unittest.mock import create_autospec

import anthropic


def fake_client():
    return create_autospec(anthropic.Anthropic(api_key="test-key"), instance=True)
