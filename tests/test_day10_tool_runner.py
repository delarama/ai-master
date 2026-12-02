"""Day 10 runs the SDK's real Tool Runner offline: a real client talks to a mock
HTTP transport that replays canned API replies, so the SDK's own loop, tool
execution and tool_result formatting are all exercised without an API key."""

import json

import anthropic
import httpx2
import pytest
from anthropic import DefaultHttpxClient

from day10_tool_runner import TOOLS, calculator, market_value, run_with_tool_runner, vehicle_history


def api_message(id_, content, stop_reason):
    return {
        "id": id_,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def tool_use(id_, name, **tool_input):
    return {"type": "tool_use", "id": id_, "name": name, "input": tool_input}


def offline_client(replies):
    """A real Anthropic client whose HTTP layer replays `replies` and records requests."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=replies[len(sent) - 1])

    http = DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.Anthropic(api_key="test-key", http_client=http, max_retries=0), sent


def test_tool_schemas_come_from_type_hints_and_docstrings():
    schemas = {t.to_dict()["name"]: t.to_dict() for t in TOOLS}
    assert schemas.keys() == {"market_value", "vehicle_history", "calculator"}
    props = schemas["market_value"]["input_schema"]["properties"]
    assert props["year"]["type"] == "integer"
    assert "kilometres" in props["mileage_km"]["description"]
    assert schemas["vehicle_history"]["input_schema"]["required"] == ["vin"]


def test_tools_call_the_shared_logic():
    assert json.loads(vehicle_history.call({"vin": "2HGFC2F59JH000001"}))["accidents"] == 1
    assert calculator.call({"expression": "17250*1.12+395"}) == "19715"
    estimate = json.loads(
        market_value.call({"make": "Honda", "model": "Civic", "year": 2018, "mileage_km": 92000})
    )
    assert estimate["currency"] == "USD"


def test_runner_drives_parallel_tools_then_answers():
    client, sent = offline_client([
        api_message(
            "m1",
            [
                tool_use("a", "vehicle_history", vin="2HGFC2F59JH000001"),
                tool_use("b", "calculator", expression="18000*0.8"),
            ],
            "tool_use",
        ),
        api_message("m2", [{"type": "text", "text": "Offer $14,400."}], "end_turn"),
    ])

    run = run_with_tool_runner(client, "Is $18,000 fair?")

    assert run.answer == "Offer $14,400."
    assert run.turns == [["vehicle_history", "calculator"], []]
    results = sent[1]["messages"][-1]["content"]  # what the runner sent back
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert results[1]["content"] == "14400"
    assert {t["name"] for t in sent[0]["tools"]} == {t.to_dict()["name"] for t in TOOLS}


def test_runner_reports_tool_errors_to_the_model():
    client, sent = offline_client([
        api_message("m1", [tool_use("a", "vehicle_history", vin="BAD")], "tool_use"),
        api_message("m2", [{"type": "text", "text": "That VIN looks invalid."}], "end_turn"),
    ])

    run = run_with_tool_runner(client, "Check VIN BAD")

    result = sent[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True
    assert "invalid VIN" in json.dumps(result["content"])
    assert run.answer == "That VIN looks invalid."


def test_max_iterations_caps_the_loop():
    looping = [api_message(f"m{i}", [tool_use(f"t{i}", "calculator", expression="1+1")], "tool_use")
               for i in range(5)]
    client, sent = offline_client(looping)

    run = run_with_tool_runner(client, "loop forever", max_iterations=2)

    assert len(sent) == 2
    assert len(run.turns) == 2


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_has_a_description(tool):
    assert tool.to_dict()["description"]


def test_cut_off_final_answer_is_flagged():
    client, _ = offline_client([
        api_message("m1", [{"type": "text", "text": "The fair price is"}], "max_tokens"),
    ])
    run = run_with_tool_runner(client, "q")
    assert run.answer.startswith("The fair price is")
    assert "cut off at max_tokens" in run.answer
