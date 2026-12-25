import json
from types import SimpleNamespace

import pytest
from sdk_fake import fake_client

from day08_tool_use import TurnLimitError
from day09_multiple_tools import TOOLS, dispatch, market_value, run_agent, vehicle_history


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_, name, **tool_input):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=tool_input)


def reply(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


def test_market_value_depreciates_with_age_and_mileage():
    newer = market_value("Honda", "Civic", 2022, 40000)["estimate"]
    older = market_value("Honda", "Civic", 2018, 92000)["estimate"]
    high_km = market_value("Honda", "Civic", 2018, 250000)["estimate"]
    assert newer > older > high_km
    low, high = market_value("honda", "CIVIC", 2018, 92000)["range"]
    assert low < older < high


def test_market_value_never_goes_negative_and_keeps_low_below_high():
    result = market_value("Honda", "Civic", 2018, 1_000_000, current_year=2026)
    low, high = result["range"]
    assert result["estimate"] == 26000 * 0.05 and 0 < low < high


@pytest.mark.parametrize(
    ("year", "mileage", "message"),
    [(1066, 1000, "outside 1950"), (2030, 0, "outside 1950"), (2018, -5, "negative")],
)
def test_market_value_rejects_impossible_inputs(year, mileage, message):
    with pytest.raises(ValueError, match=message):
        market_value("Honda", "Civic", year, mileage, current_year=2026)


def test_market_value_rejects_unknown_models():
    with pytest.raises(ValueError, match="no market data"):
        market_value("Lada", "Niva", 2010, 100000)


@pytest.mark.parametrize(
    "vin",
    [
        "SHORT",
        "2HGFC2F59JH00000I",
        "",
        "!!!!!!!!!!!!!!!!!",
        "2HGFC2F5 JH000001",
        "2HGFC2F59JH00000É",
    ],
)
def test_vehicle_history_validates_vin(vin):
    with pytest.raises(ValueError, match="invalid VIN"):
        vehicle_history(vin)


def test_vehicle_history_known_and_unknown():
    assert vehicle_history(" 2hgfc2f59jh000001 ")["accidents"] == 1
    assert vehicle_history("1HGCM82633A004352")["note"] == "no records found"


def test_registry_names_match_definitions_and_schemas_are_strict():
    for name, tool in TOOLS.items():
        assert tool.definition["name"] == name
        assert tool.definition["input_schema"]["additionalProperties"] is False


def test_dispatch_returns_json_and_turns_bad_calls_into_errors():
    ok = dispatch("vehicle_history", {"vin": "2HGFC2F59JH000001"})
    assert json.loads(ok["content"])["owners"] == 1
    assert dispatch("calculator", {"expression": "17250*1.12+395"})["content"] == "19715"
    assert dispatch("market_value", {"make": "Honda"})["is_error"] is True  # missing args
    assert dispatch("weather", {})["is_error"] is True


def test_run_agent_handles_parallel_calls_then_answers():
    client = fake_client()
    client.messages.create.side_effect = [
        reply(
            tool_use("a", "market_value", make="Honda", model="Civic", year=2018, mileage_km=92000),
            tool_use("b", "vehicle_history", vin="2HGFC2F59JH000001"),
            stop_reason="tool_use",
        ),
        reply(
            tool_use("c", "calculator", expression="(18000-14500)/14500*100"),
            stop_reason="tool_use",
        ),
        reply(text("Overpriced by about 24%; offer $14,500.")),
    ]

    result = run_agent(client, "question")

    assert result.calls == ["market_value", "vehicle_history", "calculator"]
    assert result.turns == 3
    assert result.answer.startswith("Overpriced")
    second = client.messages.create.call_args_list[1].kwargs
    assert {t["name"] for t in second["tools"]} == set(TOOLS)
    assert [r["tool_use_id"] for r in second["messages"][2]["content"]] == ["a", "b"]


@pytest.mark.parametrize(
    "choice",
    [None, {"type": "auto", "disable_parallel_tool_use": True}, {"type": "none"}],
)
def test_run_agent_passes_tool_choice_through(choice):
    client = fake_client()
    client.messages.create.return_value = reply(text("ok"))
    run_agent(client, "q", tool_choice=choice)
    sent = client.messages.create.call_args.kwargs["tool_choice"]
    assert sent == (choice or {"type": "auto"})
    assert sent["type"] in {"auto", "none"}  # forced choices are rejected by current models


def test_run_agent_gives_up_after_max_turns():
    client = fake_client()
    client.messages.create.return_value = reply(
        tool_use("x", "calculator", expression="1+1"), stop_reason="tool_use"
    )
    with pytest.raises(TurnLimitError, match="No final answer"):
        run_agent(client, "q", max_turns=2)


def test_market_value_uses_the_current_year_not_a_hard_coded_one():
    this_year = market_value("Honda", "Civic", 2018, 92000, current_year=2026)["estimate"]
    next_year = market_value("Honda", "Civic", 2018, 92000, current_year=2027)["estimate"]
    assert next_year < this_year  # one more year of depreciation
