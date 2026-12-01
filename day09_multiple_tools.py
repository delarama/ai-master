"""Day 09 — Multiple tools & tool choice.

A used-car pricing assistant with three tools. Claude picks which to call (often
several at once) from the tool descriptions:

- `market_value`   — typical private-sale price for a make/model/year/mileage
- `vehicle_history` — accident and service records for a VIN
- `calculator`     — exact arithmetic (reused from Day 08)

Tools live in a registry of name -> (definition, handler), so adding a tool is
one entry. `tool_choice` controls *whether* tools may be used:

- {"type": "auto"}                                     model decides (default)
- {"type": "auto", "disable_parallel_tool_use": True}  at most one call per turn
- {"type": "none"}                                     answer without tools

Current models reject forced choices ({"type": "any"} / {"type": "tool"}), so to
steer towards a tool, say so in the prompt and the tool description.

The market and history data are canned stand-ins for real APIs.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    friendly_api_errors,
    make_client,
    response_text,
    stop_warning,
)
from day08_tool_use import CALCULATOR_TOOL, calculate, format_number

QUESTION = (
    "Someone is selling a 2018 Honda Civic with 92,000 km, VIN 2HGFC2F59JH000001, "
    "for $18,000. Is that a fair price given its history? If it's high, suggest a "
    "counter-offer and show the % difference."
)

# --- canned data standing in for real services --------------------------------
_BASE_VALUES = {("honda", "civic"): 26000, ("toyota", "corolla"): 25000}
_HISTORIES = {
    "2HGFC2F59JH000001": {"accidents": 1, "owners": 1, "last_service_km": 85000},
}


def market_value(make: str, model: str, year: int, mileage_km: int) -> dict[str, Any]:
    """Rough private-sale value: 7% depreciation a year, minus $0.03/km over 15k km/yr."""
    base = _BASE_VALUES.get((make.lower(), model.lower()))
    if base is None:
        raise ValueError(f"no market data for {make} {model}")
    age = max(0, 2026 - year)
    value = base * 0.93**age
    excess_km = max(0, mileage_km - 15000 * age)
    value -= excess_km * 0.03
    low, high = round(value * 0.93, -2), round(value * 1.07, -2)
    return {"estimate": round(value, -2), "range": [low, high], "currency": "USD"}


def vehicle_history(vin: str) -> dict[str, Any]:
    """Accident/ownership record for a VIN (17 characters, no I/O/Q)."""
    vin = vin.strip().upper()
    if len(vin) != 17 or set(vin) & set("IOQ"):
        raise ValueError(f"invalid VIN {vin!r}")
    return _HISTORIES.get(vin, {"accidents": 0, "owners": None, "note": "no records found"})


# --- tool registry ------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    definition: dict[str, Any]
    handler: Callable[..., Any]


TOOLS: dict[str, Tool] = {
    "market_value": Tool(
        {
            "name": "market_value",
            "description": "Typical private-sale price range for a used car. Use before "
            "judging whether an asking price is fair.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "make": {"type": "string"},
                    "model": {"type": "string"},
                    "year": {"type": "integer"},
                    "mileage_km": {"type": "integer"},
                },
                "required": ["make", "model", "year", "mileage_km"],
                "additionalProperties": False,
            },
        },
        market_value,
    ),
    "vehicle_history": Tool(
        {
            "name": "vehicle_history",
            "description": "Accident, ownership and service history for a 17-character VIN.",
            "input_schema": {
                "type": "object",
                "properties": {"vin": {"type": "string"}},
                "required": ["vin"],
                "additionalProperties": False,
            },
        },
        vehicle_history,
    ),
    "calculator": Tool(CALCULATOR_TOOL, lambda expression: format_number(calculate(expression))),
}


def dispatch(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Run one tool call from the registry; failures become is_error results."""
    try:
        tool = TOOLS[name]
    except KeyError:
        return {"type": "tool_result", "content": f"Error: unknown tool {name!r}", "is_error": True}
    try:
        output = tool.handler(**tool_input)
        content = output if isinstance(output, str) else json.dumps(output)
        return {"type": "tool_result", "content": content}
    except (ValueError, TypeError) as exc:  # TypeError: missing/extra arguments
        return {"type": "tool_result", "content": f"Error: {exc}", "is_error": True}


@dataclass
class RunResult:
    answer: str
    calls: list[str]  # tool names in call order
    turns: int


def run_agent(
    client: anthropic.Anthropic,
    question: str,
    tool_choice: dict[str, Any] | None = None,
    max_turns: int = 8,
) -> RunResult:
    """Tool loop over the whole registry (see Day 08 for the loop itself)."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    calls: list[str] = []
    for turn in range(1, max_turns + 1):
        response = client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=DEFAULT_MAX_TOKENS,
            tools=[t.definition for t in TOOLS.values()],
            tool_choice=tool_choice or {"type": "auto"},
            messages=messages,
        )
        if response.stop_reason != "tool_use":
            answer = response_text(response)
            if warning := stop_warning(response.stop_reason):
                answer = f"{answer}\n[warning: {warning}]"
            return RunResult(answer, calls, turn)

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type == "tool_use":
                calls.append(block.name)
                results.append({**dispatch(block.name, block.input), "tool_use_id": block.id})
        messages.append({"role": "user", "content": results})
    raise RuntimeError(f"No final answer after {max_turns} turns")


if __name__ == "__main__":
    with friendly_api_errors():
        client = make_client()
        for label, choice in [
            ("auto (parallel allowed)", {"type": "auto"}),
            ("auto, one call per turn", {"type": "auto", "disable_parallel_tool_use": True}),
            ("none (no tools)", {"type": "none"}),
        ]:
            result = run_agent(client, QUESTION, tool_choice=choice)
            print(f"=== tool_choice: {label} — {result.turns} turn(s), calls: {result.calls}")
            print(result.answer, end="\n\n")
