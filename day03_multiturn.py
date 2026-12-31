"""Day 03 — Multi-turn conversations.

The Messages API is stateless: every call must resend the whole conversation.
This script keeps the history in a small `Conversation` class, lets you haggle
with the Day 01 seller over several turns, and trims old turns so long chats
stay within a token budget.

Run it and type offers; enter an empty line (or Ctrl-D) to stop.
"""

from dataclasses import dataclass, field

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    SELLER_SYSTEM_PROMPT,
    friendly_api_errors,
    make_client,
    response_text,
    stop_warning,
)

Message = anthropic.types.MessageParam


@dataclass
class Conversation:
    """Message history for one chat, kept in the strict user/assistant order the API needs."""

    system: str
    max_turns: int = 10  # one turn = one user message + one assistant reply
    messages: list[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1, or the pending message is dropped.")

    def add_user(self, text: str) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            raise ValueError("Two user messages in a row; add the assistant reply first.")
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        if not self.messages or self.messages[-1]["role"] != "user":
            raise ValueError("An assistant reply must follow a user message.")
        self.messages.append({"role": "assistant", "content": text})

    def drop_pending_user(self) -> None:
        """Remove an unanswered user message so the history stays valid to resend."""
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

    def window(self) -> list[Message]:
        """The messages to send: the most recent `max_turns` turns, always starting with a user."""
        keep = self.max_turns * 2
        if self.messages and self.messages[-1]["role"] == "user":
            keep -= 1  # the pending user message counts toward the newest turn
        # Alternation is enforced on insert, so an even/odd slice always starts on a user turn.
        return self.messages[-keep:]


def ask(client: anthropic.Anthropic, convo: Conversation, text: str) -> str:
    """Send `text` as the next user turn, record the reply in history, and return it."""
    convo.add_user(text)
    try:
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=convo.system,
            messages=convo.window(),
        )
    except BaseException:
        # A failed call (rate limit, outage, Ctrl-C) must not leave an unanswered user
        # message behind: the next ask() would be "two user messages in a row".
        convo.drop_pending_user()
        raise
    reply = response_text(response)
    if not reply.strip():
        # A refusal, or max_tokens hit before any text, gives no reply to store. An empty
        # (or whitespace-only: the API rejects that too) assistant message would make every
        # later request invalid, so roll the turn back.
        convo.drop_pending_user()
        return f"[no reply: stop_reason={response.stop_reason}; try rephrasing]"
    convo.add_assistant(reply)
    # Cut off mid-reply: keep what was said (the history stays valid), but tell the user.
    # The warning goes only to the caller, never into the history we resend.
    if warning := stop_warning(response.stop_reason):
        return f"{reply}\n[warning: {warning}]"
    return reply


def chat_loop(client: anthropic.Anthropic, convo: Conversation) -> None:
    while True:
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            break
        if not text:
            break
        print(f"seller> {ask(client, convo, text)}")


if __name__ == "__main__":
    with friendly_api_errors():
        chat_loop(make_client(), Conversation(system=SELLER_SYSTEM_PROMPT))
