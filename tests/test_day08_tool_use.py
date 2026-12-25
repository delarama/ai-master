from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

from day08_tool_use import (
    CALCULATOR_TOOL,
    TurnLimitError,
    ask_with_tools,
    calculate,
    format_number,
    run_tool,
)


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, expression, name="calculator"):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input={"expression": expression})


def reply(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("17250 * 1.12 + 395", 19715.0), ("(2 + 3) * 4", 20), ("-7 // 2", -4), ("2 ** 10", 1024)],
)
def test_calculate_does_arithmetic(expression, expected):
    assert calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "open('x')",
        "a + 1",
        "1 / 0",
        "2 ** 1000",
        "1 +",
        "1e308 ** 2",  # OverflowError used to escape and crash the tool loop
        "1e308 * 10",  # inf used to be returned to the model
    ],
)
def test_calculate_rejects_anything_but_arithmetic(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_format_number_hides_float_noise():
    assert format_number(17250 * 1.12 + 395) == "19715"
    assert format_number(0.1 + 0.2) == "0.3"


def test_run_tool_reports_errors_to_the_model():
    assert run_tool("calculator", {"expression": "6*7"}) == {"type": "tool_result", "content": "42"}
    bad = run_tool("calculator", {"expression": "import os"})
    assert bad["is_error"] is True and bad["content"].startswith("Error:")
    assert run_tool("weather", {})["is_error"] is True


def test_tool_schema_requires_expression():
    schema = CALCULATOR_TOOL["input_schema"]
    assert schema["required"] == ["expression"]
    assert schema["additionalProperties"] is False


def test_ask_with_tools_runs_calls_and_returns_final_answer():
    client = fake_client()
    client.messages.create.side_effect = [
        reply(
            text("Let me compute."),
            tool_use("t1", "17250*1.12+395"),
            tool_use("t2", "17250/21800*100"),
            stop_reason="tool_use",
        ),
        reply(text("The buyer pays $19,715; you recover about 79%.")),
    ]

    answer, calls = ask_with_tools(client, "question")

    assert answer.startswith("The buyer pays $19,715")
    assert calls == 2
    second = client.messages.create.call_args_list[1].kwargs["messages"]
    assert second[1]["role"] == "assistant"  # full assistant content kept
    results = second[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]  # both results in one message
    assert results[0]["content"] == "19715"


def test_ask_with_tools_gives_up_after_max_turns():
    client = fake_client()
    client.messages.create.return_value = reply(tool_use("t", "1+1"), stop_reason="tool_use")
    with pytest.raises(TurnLimitError, match="No final answer"):
        ask_with_tools(client, "q", max_turns=3)
    assert client.messages.create.call_count == 3


def test_run_tool_turns_overflow_into_an_error_result():
    result = run_tool("calculator", {"expression": "1e308 ** 2"})
    assert result["is_error"] is True


def test_ask_with_tools_flags_a_cut_off_final_answer():
    client = fake_client()
    client.messages.create.return_value = reply(text("The total is"), stop_reason="max_tokens")
    answer, _ = ask_with_tools(client, "q")
    assert answer.startswith("The total is")
    assert "cut off at max_tokens" in answer


def test_run_tool_loop_omits_tool_choice_unless_given():
    from day08_tool_use import run_tool_loop

    client = fake_client()
    client.messages.create.return_value = reply(text("done"))
    run = run_tool_loop(client, "q", [CALCULATOR_TOOL], run_tool)
    assert "tool_choice" not in client.messages.create.call_args.kwargs
    assert (run.answer, run.calls, run.turns) == ("done", [], 1)


def test_calculate_rejects_booleans():
    with pytest.raises(ValueError):
        calculate("True + 1")


@pytest.mark.parametrize(
    "expression",
    [
        "(((10**100)**100)**100)**100",  # 10**10 digits: used to hang the process
        "((10**100)**100)**100",
        "9**99*9**99*9**99*9**99",  # a chain of in-range factors
        "-(10**100)**4",
    ],
)
def test_huge_results_are_refused_before_they_are_computed(expression):
    import time

    start = time.perf_counter()
    with pytest.raises(ValueError, match="too large"):
        calculate(expression)
    assert time.perf_counter() - start < 0.5


def test_ordinary_powers_still_work():
    assert calculate("2**10") == 1024
    assert calculate("1.07**5") == pytest.approx(1.4025517307)
    assert calculate("0.5**-10") == 1024


@pytest.mark.parametrize("bad", [42, None, ["1+1"]])
def test_non_string_expression_is_a_tool_error_not_a_crash(bad):
    result = run_tool("calculator", {"expression": bad})
    assert result["is_error"] and "must be a string" in result["content"]


def test_turn_limit_error_is_still_a_runtime_error():
    # Callers that caught RuntimeError before keep working.
    assert issubclass(TurnLimitError, RuntimeError)
