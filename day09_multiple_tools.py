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
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import anthropic

from common import (
    friendly_api_errors,
    make_client,
)
from day08_tool_use import (
    CALCULATOR_TOOL,
    ToolRun,
    TurnLimitError,
    calculate,
    format_number,
    run_tool_loop,
)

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


SCRAP_FLOOR = 0.05  # share of the new price a running car is always worth, at least


def market_value(
    make: str, model: str, year: int, mileage_km: int, current_year: int | None = None
) -> dict[str, Any]:
    """Rough private-sale value: 7% depreciation a year, minus $0.03/km over 15k km/yr.

    Never below a scrap floor (5% of the new price): a car with a million km is
    worth little, not a negative amount, and a negative "estimate" would send
    the model's counter-offer maths somewhere absurd.
    """
    base = _BASE_VALUES.get((make.lower(), model.lower()))
    if base is None:
        raise ValueError(f"no market data for {make} {model}")
    this_year = current_year or date.today().year
    if not 1950 <= year <= this_year + 1:  # same plausible range as Day 06's checks
        raise ValueError(f"year {year} is outside 1950-{this_year + 1}")
    if mileage_km < 0:
        raise ValueError("mileage can't be negative")
    age = max(0, this_year - year)
    value = base * 0.93**age
    excess_km = max(0, mileage_km - 15000 * age)
    value = max(value - excess_km * 0.03, base * SCRAP_FLOOR)
    low, high = round(value * 0.93, -2), round(value * 1.07, -2)
    return {"estimate": round(value, -2), "range": [low, high], "currency": "USD"}


VIN_PATTERN = re.compile(r"[A-HJ-NPR-Z0-9]{17}")  # I, O and Q are never used


def vehicle_history(vin: str) -> dict[str, Any]:
    """Accident/ownership record for a VIN (17 letters and digits, no I/O/Q)."""
    vin = vin.strip().upper()
    if not VIN_PATTERN.fullmatch(vin):  # length alone let "!!!!!!!!!!!!!!!!!" through
        raise ValueError(f"invalid VIN {vin!r}")
    return _HISTORIES.get(vin, {"accidents": 0, "owners": None, "note": "no records found"})


# --- tool registry ------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    definition: anthropic.types.ToolParam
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


def run_agent(
    client: anthropic.Anthropic,
    question: str,
    tool_choice: anthropic.types.ToolChoiceParam | None = None,
    max_turns: int = 8,
) -> ToolRun:
    """Answer `question` with every tool in the registry (loop: Day 08's run_tool_loop)."""
    return run_tool_loop(
        client,
        question,
        tools=[t.definition for t in TOOLS.values()],
        dispatch=dispatch,
        tool_choice=tool_choice or {"type": "auto"},
        max_turns=max_turns,
    )


if __name__ == "__main__":
    with friendly_api_errors():
        client = make_client()
        choices: list[tuple[str, anthropic.types.ToolChoiceParam]] = [
            ("auto (parallel allowed)", {"type": "auto"}),
            ("auto, one call per turn", {"type": "auto", "disable_parallel_tool_use": True}),
            ("none (no tools)", {"type": "none"}),
        ]
        for label, choice in choices:
            try:
                result = run_agent(client, QUESTION, tool_choice=choice)
            except TurnLimitError as exc:  # report it and go on to the next setting
                print(f"=== tool_choice: {label} — {exc}\n")
                continue
            print(f"=== tool_choice: {label} — {result.turns} turn(s), calls: {result.calls}")
            print(result.answer, end="\n\n")
