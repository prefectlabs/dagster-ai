"""Match a record to one entry in a list the application already has."""

import dagster as dg
import pytest

from dagster_ai import (
    AI,
    ConfigurationError,
    DecisionAdapter,
    DecisionInput,
    MapResults,
    Match,
    Reply,
    TransientError,
    Unresolved,
    match,
    ops,
)

SAME = {"AWS EMEA": "Amazon Web Services", "DELTA 0062341": "Delta Air Lines"}
VENDORS = ["Amazon", "Amazon Web Services", "Delta Air Lines", "Delta Dental"]
NONE = "None of these"


@pytest.fixture
def client():
    requests = []

    class Judge(DecisionAdapter):
        capabilities = frozenset({"classify"})

        def invoke(self, request):
            requests.append(request)
            text = request.state.get("text") or request.state.get("memo")
            if text == "offline":
                raise TransientError("offline")
            if text == "abstain":
                return Reply(key=request.key, value=None)
            # A guess is the first entry of whichever group the model sees.
            answer = request.options[0] if text == "guess" else SAME.get(text, text)
            value = answer if answer in request.options else NONE
            confidence = 0.4 if text in ("guess", "vague") else 0.9
            return Reply(key=request.key, value=value, confidence=confidence)

    class Client(AI):
        def adapters(self):
            return {"judge": Judge("v1")}

    return Client(decision_model="judge", retries=0), requests


def test_returns_the_matching_candidate_or_none(client):
    ai, calls = client
    assert ai.match("AWS EMEA", VENDORS) == "Amazon Web Services"
    assert ai.match("JOES PIZZA", VENDORS) is None
    assert [c.operation for c in calls] == ["classify"] * 2
    assert calls[0].options == (*VENDORS, NONE)
    assert "same" in calls[0].question


def test_map_checks_every_input_against_the_same_candidates(client):
    ai, calls = client
    charges = ["AWS EMEA", "JOES PIZZA", "DELTA 0062341"]
    result = ai.match.map(charges, iter(VENDORS))
    assert isinstance(result, MapResults)
    assert result.inputs() == charges
    assert result.outputs() == ["Amazon Web Services", None, "Delta Air Lines"]
    keyed = ai.match.map({7: "AWS EMEA", 8: "JOES PIZZA"}, VENDORS)
    assert keyed == {7: "Amazon Web Services", 8: None}
    assert len(calls) == 3


def test_returns_original_records(client):
    ai, calls = client
    records = [{"id": i, "name": name, "tax_id": "secret"} for i, name in enumerate(VENDORS)]
    found = ai.match("AWS EMEA", records, key=lambda v: v["name"])
    assert found is records[1]
    assert "secret" not in str(calls)
    detail = ai.match("AWS EMEA", records, key=lambda v: v["name"], details=True)
    assert detail.value is records[1] and detail.index == 1 and detail.cached


def test_mapped_results_can_be_candidates(client):
    ai, _ = client
    vendors = ai.redact.map(VENDORS)
    assert ai.match("AWS EMEA", vendors) == "Amazon Web Services"


def test_instructions_and_approved_fields_reach_the_model(client):
    ai, calls = client
    ai = ai.model_copy(update={"field_inputs": {"match": ["memo"]}})
    rule = "Treat subsidiaries as separate companies."
    assert ai.match({"memo": "AWS EMEA"}, VENDORS, instructions=rule) == "Amazon Web Services"
    assert rule in calls[0].question
    assert calls[0].state == {"memo": "AWS EMEA"}


def test_details_separate_no_match_from_uncertainty(client):
    ai, _ = client
    none, vague = ai.match.map(
        ["JOES PIZZA", "vague"], VENDORS, min_confidence=0.8, details=True
    ).outputs()
    assert isinstance(none, Match)
    assert none.resolved and none.value is None and none.index is None
    assert none.confidence == 0.9 and none.model == "judge"
    assert not vague.resolved and vague.value is None and vague.reason == "low confidence"
    with pytest.raises(Unresolved):
        ai.match("vague", VENDORS, min_confidence=0.8)
    with pytest.raises(Unresolved):
        ai.match("abstain", VENDORS)


def test_repeated_names(client):
    ai, calls = client
    twins = [{"id": 1, "name": "Delta Air Lines"}, {"id": 2, "name": "Delta Air Lines"}]
    records = [*twins, {"id": 3, "name": "Amazon"}]

    def name(vendor):
        return vendor["name"]

    # The shared name goes to the model once. Only a match on it is ambiguous.
    assert ai.match("Amazon", records, key=name) is records[2]
    assert calls[0].options == ("Delta Air Lines", "Amazon", NONE)
    with pytest.raises(Unresolved, match="share"):
        ai.match("DELTA 0062341", records, key=name)
    answer = ai.match("DELTA 0062341", records, key=name, details=True)
    assert not answer.resolved and answer.value is None and "share" in answer.reason
    # Equal entries are interchangeable.
    assert ai.match("Amazon", ["Amazon", "Amazon"]) == "Amazon"


def test_long_list_narrows_in_groups(client):
    ai, calls = client
    vendors = [f"Vendor {i}" for i in range(9)] + ["Amazon Web Services"]
    assert ai.match("AWS EMEA", vendors, group_size=4) == "Amazon Web Services"
    # Three groups cover every candidate, then the only pick is confirmed.
    assert sorted(len(c.options) - 1 for c in calls[:3]) == [2, 4, 4]
    assert {o for c in calls[:3] for o in c.options} == {*vendors, NONE}
    assert calls[3].options == ("Amazon Web Services", NONE)
    assert len(calls) == 4


def test_long_list_without_a_match_needs_no_final_question(client):
    ai, calls = client
    vendors = [f"Vendor {i}" for i in range(8)]
    answer = ai.match("JOES PIZZA", vendors, group_size=4, details=True)
    assert answer.resolved and answer.value is None and answer.confidence == 0.9
    assert len(calls) == 2


def test_groups_repeat_until_one_question_remains(client):
    ai, calls = client
    vendors = [f"Vendor {i}" for i in range(8)]
    assert ai.match("guess", vendors, group_size=2) == "Vendor 0"
    assert len(calls) == 4 + 2 + 1


def test_cutoff_applies_to_the_final_answer(client):
    ai, _ = client
    vendors = [f"Vendor {i}" for i in range(8)]
    options = dict(group_size=4, min_confidence=0.8, details=True)
    guess, vague = ai.match.map(["guess", "vague"], vendors, **options).outputs()
    for answer in (guess, vague):
        assert not answer.resolved and answer.value is None
        assert answer.reason == "low confidence"
    with pytest.raises(Unresolved):
        ai.match("vague", vendors, group_size=4, min_confidence=0.8)
    strict = ai.model_copy(update={"min_confidence": 0.8})
    assert not strict.match("vague", vendors, group_size=4, details=True).resolved


@pytest.mark.parametrize("size", [2, 100])
def test_uncertain_and_failed_groups_are_unresolved(client, size):
    ai, _ = client
    rows = ["abstain", "offline", "AWS EMEA"]
    abstained, failed, found = ai.match.map(
        rows, VENDORS, group_size=size, details=True, on_error="record"
    ).outputs()
    assert not abstained.resolved and abstained.reason
    assert not failed.resolved and failed.error == "TransientError"
    assert found.value == "Amazon Web Services"
    with pytest.raises(Unresolved):
        ai.match("abstain", VENDORS, group_size=size)
    with pytest.raises(TransientError):
        ai.match("offline", VENDORS, group_size=size)


def test_growing_a_long_list_reuses_unchanged_groups(client):
    ai, calls = client
    vendors = [f"Vendor {i}" for i in range(8)]
    ai.match("JOES PIZZA", vendors, group_size=4)
    ai.match("JOES PIZZA", [*vendors, "Vendor 8"], group_size=4)
    assert len(calls) == 3


def test_empty_candidates_need_no_model():
    assert AI().match("AWS EMEA", []) is None
    [answer] = AI().match.map(["AWS EMEA"], [], details=True).outputs()
    assert answer.resolved and answer.value is None


def test_match_supplies_its_own_question(client):
    ai, _ = client
    row = DecisionInput(
        identity="row-a",
        revision="1",
        field="Charge.vendor",
        question="Which vendor?",
        evidence={"text": "AWS EMEA"},
    )
    with pytest.raises(ConfigurationError, match="question"):
        ai.match(row, VENDORS)


@pytest.mark.parametrize(
    ("candidates", "options"),
    [
        ("Amazon", {}),
        ({"id": 1}, {}),
        ([{"name": "Amazon"}], {}),
        ([""], {}),
        ([NONE], {}),
        (VENDORS, {"key": "name"}),
        (VENDORS, {"group_size": 1}),
        (VENDORS, {"group_size": True}),
        (VENDORS, {"min_confidence": 2}),
        (VENDORS, {"on_error": "record"}),
    ],
)
def test_invalid_settings_fail_before_inference(client, candidates, options):
    ai, calls = client
    with pytest.raises(ConfigurationError):
        ai.match("AWS EMEA", candidates, **options)
    assert not calls


def test_standalone_and_operation_model(client):
    ai, _ = client
    assert ops.match is match
    pinned = ai.model_copy(update={"decision_model": None, "operation_models": {"match": "judge"}})
    assert pinned.match("AWS EMEA", VENDORS) == "Amazon Web Services"


@pytest.mark.parametrize("upstream", [True, False])
def test_asset_reads_candidates_from_a_list_or_another_asset(client, upstream):
    ai, _ = client

    @dg.asset
    def charges():
        return ["AWS EMEA", "JOES PIZZA"]

    @dg.asset
    def vendors():
        return VENDORS

    matched = AI.asset.match.map(charges, vendors if upstream else VENDORS, name="matched")
    assert matched.dependency_keys == {charges.key} | ({vendors.key} if upstream else set())
    run = dg.materialize_to_memory([charges, vendors, matched], resources={"ai": ai})
    assert run.output_for_node("matched").outputs() == ["Amazon Web Services", None]
