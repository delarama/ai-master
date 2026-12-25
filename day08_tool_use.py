"""Day 08 — Tool use: a single calculator tool.

Claude is good with language and unreliable at exact arithmetic, so we give it a
`calculator` tool. The loop:

1. Send the question plus the tool definition (name, description, JSON schema).
2. If `stop_reason == "tool_use"`, run each requested call locally and send the
   results back as `tool_result` blocks in the next user message.
3. Repeat until the model answers in plain text (`stop_reason == "end_turn"`).

The calculator parses expressions with `ast` and allows only numbers and
arithmetic operators. Never `eval()` model output: it's untrusted input.
"""

import ast
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic

from common import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    final_answer,
    friendly_api_errors,
    make_client,
)

QUESTION = (
    "I'm selling my Civic for $17,250 and the buyer pays 12% sales tax plus a $395 "
    "registration fee. If I paid $21,800 three years ago, what's the buyer's total, "
    "and what percentage of my purchase price am I getting back?"
)

CALCULATOR_TOOL: anthropic.types.ToolParam = {
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression exactly. Supports + - * / // % ** and "
        "parentheses. Use it for every calculation instead of doing maths in your head."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "e.g. '17250 * 1.12 + 395'"},
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
}

_OPERATORS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


_MAX_DIGITS = 308  # about the float limit: nothing useful about a car price is bigger


def _bounded(value: float) -> float:
    """Reject results beyond float range, so a chain of multiplications can't
    grow an int without limit either."""
    if abs(value) > 10**_MAX_DIGITS:
        raise ValueError("result is too large to represent")
    return value


def calculate(expression: str) -> float:
    """Safely evaluate an arithmetic expression; raises ValueError on anything else."""

    def walk(node: ast.AST) -> float:
        value = getattr(node, "value", None)
        if isinstance(node, ast.Constant) and isinstance(value, (int, float)):
            if isinstance(value, bool):  # True/False are ints in Python; not numbers here
                raise ValueError("booleans are not numbers")
            return value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100:
                    raise ValueError("exponent too large")
                # Each level can be small and the tower still enormous:
                # (((10**100)**100)**100)**100 has 10**10 digits and hangs the process.
                # Python's ints are unbounded, so check the size *before* computing.
                if abs(left) > 1 and right > 0 and right * math.log10(abs(left)) > _MAX_DIGITS:
                    raise ValueError("result is too large to represent")
            return _bounded(_OPERATORS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")

    if not isinstance(expression, str):
        raise ValueError(f"expression must be a string, got {type(expression).__name__}")
    try:
        result = walk(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(str(exc)) from exc
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("result is too large to represent")
    return result


def format_number(value: float) -> str:
    """Hide float noise (19715.000000000004 -> 19715) while keeping real precision."""
    return f"{value:.12g}"


def run_tool(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Execute one tool call and wrap the outcome as a tool_result content block."""
    try:
        if name != "calculator":
            raise ValueError(f"unknown tool {name!r}")
        result = calculate(tool_input["expression"])
        return {"type": "tool_result", "content": format_number(result)}
    except (ValueError, KeyError) as exc:
        # Report the failure to the model instead of crashing; it can fix the call.
        return {"type": "tool_result", "content": f"Error: {exc}", "is_error": True}


class TurnLimitError(RuntimeError):
    """The model was still calling tools when the loop hit `max_turns`."""


@dataclass
class ToolRun:
    """Outcome of a tool loop: the final answer, tools called in order, turns taken."""

    answer: str
    calls: list[str]
    turns: int


def run_tool_loop(
    client: anthropic.Anthropic,
    question: str,
    tools: list[anthropic.types.ToolParam],
    dispatch: Callable[[str, dict[str, Any]], dict[str, Any]],
    tool_choice: anthropic.types.ToolChoiceParam | None = None,
    max_turns: int = 8,
) -> ToolRun:
    """The generic tool loop: call, run requested tools via `dispatch`, repeat until done.

    `dispatch(name, input)` must return a tool_result block (without tool_use_id).
    Day 09 reuses this with a bigger tool set.
    """
    messages: list[anthropic.types.MessageParam] = [{"role": "user", "content": question}]
    calls: list[str] = []
    request: dict[str, Any] = {"model": DEFAULT_MODEL, "max_tokens": DEFAULT_MAX_TOKENS}
    if tool_choice:
        request["tool_choice"] = tool_choice
    for turn in range(1, max_turns + 1):
        response = client.messages.create(**request, tools=tools, messages=messages)
        if response.stop_reason != "tool_use":
            return ToolRun(final_answer(response), calls, turn)

        # Keep the full assistant content (thinking + tool_use blocks), not just text.
        messages.append({"role": "assistant", "content": response.content})
        results: list[Any] = []
        for block in response.content:
            if block.type == "tool_use":
                calls.append(block.name)
                results.append({**dispatch(block.name, block.input), "tool_use_id": block.id})
        # All results for one turn go back together in a single user message.
        messages.append({"role": "user", "content": results})
    raise TurnLimitError(
        f"No final answer after {max_turns} turns: the model was still calling tools"
    )


def ask_with_tools(
    client: anthropic.Anthropic, question: str, max_turns: int = 8
) -> tuple[str, int]:
    """Answer `question` with the calculator. Returns (final answer, number of tool calls)."""
    run = run_tool_loop(client, question, [CALCULATOR_TOOL], run_tool, max_turns=max_turns)
    return run.answer, len(run.calls)


if __name__ == "__main__":
    with friendly_api_errors():
        try:
            answer, calls = ask_with_tools(make_client(), QUESTION)
        except TurnLimitError as exc:  # a message, not a traceback
            raise SystemExit(str(exc)) from exc
        print(answer)
        print(f"\n--- calculator calls: {calls}")
