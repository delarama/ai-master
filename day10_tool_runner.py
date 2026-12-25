"""Day 10 — Tool Runner: let the SDK drive the agentic loop.

Days 08–09 wrote the tool loop by hand (call → run tools → send results → repeat).
The SDK's Tool Runner does that loop for you:

- `@beta_tool` turns a typed Python function into a tool. The JSON schema comes
  from the type hints and the descriptions from the docstring's `Args:` section.
- `client.beta.messages.tool_runner(...)` runs the loop. Iterate it to see each
  assistant turn as it happens, or call `.until_done()` for just the final message.
- `max_iterations` caps the turns, just like `max_turns` did in Day 08.

Same pricing assistant as Day 09, same tool logic, about a third of the loop code.
Write the loop yourself only when you need control the runner doesn't give you.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import anthropic
from anthropic import beta_tool
from anthropic.lib.tools import BetaFunctionTool

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    final_answer,
    friendly_api_errors,
    make_client,
)
from day08_tool_use import calculate, format_number
from day09_multiple_tools import QUESTION
from day09_multiple_tools import market_value as _market_value
from day09_multiple_tools import vehicle_history as _vehicle_history


# Tools: thin typed wrappers, so the schema is generated from the signatures.
# Errors are raised normally; the runner reports them to the model as is_error results.
@beta_tool
def market_value(make: str, model: str, year: int, mileage_km: int) -> str:
    """Typical private-sale price range for a used car. Use before judging a price.

    Args:
        make: Manufacturer, e.g. "Honda".
        model: Model name, e.g. "Civic".
        year: Model year.
        mileage_km: Odometer reading in kilometres.
    """
    return json.dumps(_market_value(make, model, year, mileage_km))


@beta_tool
def vehicle_history(vin: str) -> str:
    """Accident, ownership and service history for a vehicle.

    Args:
        vin: The 17-character vehicle identification number.
    """
    return json.dumps(_vehicle_history(vin))


@beta_tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Use for every calculation.

    Args:
        expression: Arithmetic using + - * / // % ** and parentheses.
    """
    return format_number(calculate(expression))


TOOLS: list[BetaFunctionTool[Any]] = [market_value, vehicle_history, calculator]


def runner_answer(final: Any, max_iterations: int) -> str:
    """The text of the runner's last message, honest about how the loop ended.

    The runner stops at `max_iterations` even mid-task; that last message holds only
    tool calls, so its text is empty. Say the limit was hit (as Day 08's loop does)
    instead of returning "". Day 25's coach uses this too.
    """
    if final.stop_reason == "tool_use":
        return (
            f"[no final answer: stopped after {max_iterations} turns with tools still "
            "being called; raise max_iterations or simplify the question]"
        )
    return final_answer(final)


@dataclass
class AgentRun:
    answer: str
    turns: list[list[str]] = field(default_factory=list)  # tool names called per turn


def run_with_tool_runner(
    client: anthropic.Anthropic, question: str, max_iterations: int = 8
) -> AgentRun:
    """Answer `question`, letting the SDK's Tool Runner drive the tool loop."""
    runner = client.beta.messages.tool_runner(
        model=DEFAULT_MODEL,
        max_tokens=DEFAULT_MAX_TOKENS,
        tools=TOOLS,
        max_iterations=max_iterations,
        messages=[{"role": "user", "content": question}],
    )
    run = AgentRun(answer="")
    for message in runner:  # one assistant message per turn
        run.turns.append([b.name for b in message.content if b.type == "tool_use"])
    run.answer = runner_answer(runner.until_done(), max_iterations)
    return run


if __name__ == "__main__":
    with friendly_api_errors():
        result = run_with_tool_runner(make_client(), QUESTION)
        for n, calls in enumerate(result.turns, 1):
            print(f"turn {n}: {', '.join(calls) or 'final answer'}")
        print(f"\n{result.answer}")
