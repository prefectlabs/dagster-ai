import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Event

import dagster as dg
import pytest
from pydantic import BaseModel

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    DecisionInput,
    InvalidResponse,
    Reply,
    SensitiveDataError,
    TransientError,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


BUSINESS = "Is there a business purpose?"
DINING = "Is this dining?"
MEAL = DecisionInput(
    identity="opaque-1",
    revision="policy-v1",
    field="finance.Expenses.dining",
    question=DINING,
    evidence={"item": "lunch"},
)
GRANTS = {"Expenses.business": ["item", "memo"], "Expenses.dining": ["item"]}


def expenses():
    rows = [("lunch", "client"), ("dinner", "birthday"), ("cable", "printer"), ("train", "visit")]
    business = [
        replace(
            MEAL,
            identity=f"opaque-{i}",
            field="finance.Expenses.business",
            question=BUSINESS,
            evidence={"item": item, "memo": memo},
        )
        for i, (item, memo) in enumerate(rows, 1)
    ]
    return business + [
        replace(MEAL, identity=b.identity, evidence={"item": b.evidence["item"]})
        for b in business[:3]
    ]


@pytest.fixture
def client():
    calls = []

    class Judge(DecisionAdapter):
        def invoke(self, request):
            calls.append(request)
            state = request.state
            if request.question == "Malformed?":
                raise InvalidResponse("malformed")
            if self.revision == "offline":
                raise TransientError("provider secret")
            if self.revision == "uncertain":
                value = 0.6
            elif request.question == BUSINESS:
                value = state["memo"] != "birthday"
            else:
                value = state.get("item") in ("dinner", "lunch")
            return Reply(key=request.key, value=value, revision="served-" + self.revision, tokens=0)

    class Remote(Judge):
        external = True

    class Client(AI):
        decision_model: str = "judge"

        def adapters(self):
            return {
                "judge": Judge("v1", 0.1),
                "second": Judge("v2", 0.2),
                "offline": Judge("offline", 0.1),
                "uncertain": Judge("uncertain", 0.1),
                "remote": Remote("remote", 0.1),
                "unpriced": Judge("unknown"),
            }

    return Client, calls


def test_seven_judgments_cannot_spend_six_calls(client):
    cls, calls = client
    ai = cls(max_rows=4, max_requests=6)
    with pytest.raises(BudgetExceeded, match="request"):
        ai.decide.map(expenses(), on_error="record", details=True)
    assert not calls and not ai.stats.calls
    with pytest.raises(BudgetExceeded, match="row"):
        cls(max_rows=3).decide.map(expenses(), details=True)
    assert not calls


def test_exact_fit_and_cached_rerun(client):
    cls, calls = client
    ai = cls(max_rows=4, max_requests=7, max_cost=0.7)
    items = expenses()
    assert ai.decide.map([], details=True).outputs() == []
    results = ai.decide.map(items, details=True).outputs()
    assert [r.value for r in results] == [True, False, True, True, True, True, False]
    assert [r.identity for r in results] == [item.identity for item in items]
    assert all(
        r.configured_revision == "v1" and r.reported_revision == "served-v1" for r in results
    )
    assert ai.stats.judgments == {"finance.Expenses.business": 4, "finance.Expenses.dining": 3}
    assert all(
        set(c.state) == ({"item", "memo"} if c.question == BUSINESS else {"item"}) for c in calls
    )
    assert ai.decide.map(items, details=True).outputs() == [
        replace(r, cached=True) for r in results
    ]
    assert ai.stats.calls == len(calls) == ai.stats.hits == 7


def test_only_distinct_changed_projections_consume_calls(client):
    cls, calls = client
    ai = cls(max_requests=8)
    items = expenses()
    ai.decide.map(items + [items[0]], details=True)
    items[1] = replace(items[1], evidence={"item": "dinner", "memo": "client"})
    assert [r.cached for r in ai.decide.map(items, details=True).outputs()] == [True, False] + [
        True
    ] * 5
    assert all(r.cached for r in ai.decide.map(items[:-1], details=True).outputs())
    assert len(calls) == 8


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "policy-v2"},
        {"identity": "opaque-2"},
        {"question": "Different?"},
        {"field": "other.Expenses.dining"},
    ],
)
def test_local_identity_changes_invalidate_only_that_decision(client, change):
    cls, calls = client
    ai = cls()
    ai.decide.map([MEAL, replace(MEAL, **change)], details=True)
    assert len(calls) == 2 and calls[0].key != calls[1].key
    assert "opaque" not in str(calls) + str(ai.trace)
    assert "policy-v" not in str(calls) + str(ai.trace)


@pytest.mark.parametrize(
    "scope",
    [
        {"tenant": "other"},
        {"account": "other"},
        {"authority": "other"},
        {"prompt_version": "other"},
        {"cache_epoch": "other"},
        {"decision_model": "second"},
    ],
)
def test_shared_store_obeys_scope_and_prompt_settings(client, tmp_path, scope):
    cls, calls = client
    path = str(tmp_path / "cache")
    cls(cache_path=path).decide.map([MEAL], details=True)
    assert cls(cache_path=path).decide.map([MEAL], details=True)[0].output.cached
    assert not cls(cache_path=path, **scope).decide.map([MEAL], details=True)[0].output.cached
    assert len(calls) == 2


@pytest.mark.parametrize(
    "policy",
    [
        {"field_inputs": {"Expenses.business": ["item", "memo"]}},
        {"field_inputs": {**GRANTS, "finance.Expenses.dining": ["memo"]}},
        {"questions": {"Expenses.dining": "Different?"}},
        {"allowed_models": ["judge"]},
    ],
)
def test_late_denial_prevents_all_calls_even_on_warm_primary(client, tmp_path, policy):
    cls, calls = client
    config = dict(
        cache_path=str(tmp_path / "cache"),
        allow_external=True,
        allowed_models=["judge", "remote"],
        fallbacks={"Expenses.dining": "remote"},
        field_inputs=GRANTS,
    )
    cls(**config).decide.map([MEAL], details=True)
    with pytest.raises(ConfigurationError):
        cls(**(config | policy)).decide.map(expenses(), on_error="record", details=True)
    assert len(calls) == 1


def test_redaction_blocks_nested_evidence_before_dispatch(client):
    cls, calls = client
    ai = cls(require_redaction=True)
    with pytest.raises(SensitiveDataError):
        ai.decide.map(
            [MEAL, replace(MEAL, evidence={"item": ["a@example.com"]})],
            on_error="record",
            details=True,
        )
    assert not calls


def test_detailed_failures_and_uncertain_answers_are_distinct():
    done = Event()
    finished = []

    class Judge(DecisionAdapter):
        def invoke(self, request):
            item = request.state["item"]
            if item == "first":
                assert done.wait(5)
            finished.append(item)
            if item == "second":
                done.set()
                raise InvalidResponse("provider secret")
            return Reply(key=request.key, value={"first": 0.95, "third": 0.6, "fourth": None}[item])

    class Client(AI):
        def adapters(self):
            return {"judge": Judge("configured")}

    items = [
        replace(MEAL, evidence={"item": name}) for name in ("first", "second", "third", "fourth")
    ]
    ai = Client(decision_model="judge")
    results = ai.decide.map(items, on_error="record", details=True).outputs()
    assert finished.index("second") < finished.index("first")
    assert [r.value for r in results] == [True, None, None, None]
    assert [r.error for r in results] == [None, "InvalidResponse", None, None]
    assert results[1].reason is None and results[1].configured_revision == "configured"
    assert results[2].p_yes == 0.6 and results[2].reason == "below threshold"
    assert results[3].p_yes is None and results[3].reason == "abstention"
    assert ai.stats.unresolved == 2 and ai.stats.errors == 1
    assert "provider secret" not in str(results) + str(ai.trace)
    rerun = ai.decide.map(items, on_error="record", details=True).outputs()
    assert [r.cached for r in rerun] == [True, False, True, True]
    assert ai.stats.calls == 5 and ai.stats.hits == 3

    with pytest.raises(InvalidResponse):
        ai.decide.map(items, details=True)
    assert ai.stats.calls == 6


def test_retry_and_fallback_reservations_include_prior_spend(client):
    cls, calls = client
    options = dict(
        retries=1,
        field_models={"Expenses.dining": "offline"},
        fallbacks={"Expenses.dining": "second"},
    )
    for limits in [dict(max_requests=4), dict(max_cost=0.69)]:
        ai = cls(**options, **limits)
        ai.decide("prior", DINING)
        with pytest.raises(BudgetExceeded):
            ai.decide.map([MEAL], on_error="record", details=True)
        assert ai.stats.calls == 1
    assert len(calls) == 2
    # After the first four attempts, the next operation needs two slots including its retry.
    ai = cls(**options, max_requests=6, max_cost=0.7)
    ai.decide("prior", DINING)
    (result,) = ai.decide.map([MEAL], details=True).outputs()
    assert result.model == "second" and result.reported_revision == "served-v2"
    assert ai.stats.requests == {"judge": 1, "offline": 2, "second": 1}
    assert ai.stats.errors == 2
    assert ai.stats.estimated_cost == pytest.approx(0.5)
    ai.label("after", ["a"], model="fixture:decisions-v1")
    assert ai.stats.calls == 5


def test_token_budget_includes_prior_spend_and_all_possible_attempts(client):
    cls, calls = client
    options = dict(retries=1, fallbacks={"Expenses.dining": "second"})
    probe = cls(**options)
    probe.decide("prior", DINING)
    probe.decide.map([MEAL], details=True)
    prior, meal = calls

    def tokens(request):
        return len(json.dumps(asdict(request), ensure_ascii=False).encode()) + request.max_tokens

    total = tokens(prior) + 4 * tokens(meal)
    ai = cls(**options, max_tokens=total - 1)
    ai.decide("prior", DINING)
    with pytest.raises(BudgetExceeded, match="token"):
        ai.decide.map([MEAL], details=True)
    assert ai.stats.calls == 1
    exact = cls(**options, max_tokens=total)
    exact.decide("prior", DINING)
    assert exact.decide.map([MEAL], details=True)[0].output.value
    exact.decide("after", DINING)
    assert exact.stats.calls == 3


def test_unknown_fallback_price_blocks_even_a_cheap_primary(client):
    cls, calls = client
    ai = cls(max_cost=1, fallbacks={"Expenses.dining": "unpriced"})
    with pytest.raises(BudgetExceeded, match="unknown price"):
        ai.decide.map([MEAL], details=True)
    assert not calls


def test_only_reachable_fallback_misses_need_capacity(client, tmp_path):
    cls, calls = client
    config = dict(cache_path=str(tmp_path / "db"), decision_model="uncertain")
    cls(**config).decide.map([MEAL], details=True)
    config.update(retry_uncertain=True, fallbacks={"Expenses.dining": "judge"})
    with pytest.raises(BudgetExceeded):
        cls(**config, max_requests=0).decide.map([MEAL], details=True)
    ai = cls(**config, max_requests=1)
    result = ai.decide.map([MEAL], details=True)[0].output
    assert result.value is True and result.model == "judge"
    assert ai.decide.map([MEAL], details=True)[0].output.cached
    assert len(calls) == 2 and ai.stats.hits == 3
    warm = cls(
        cache_path=config["cache_path"],
        max_requests=0,
        retry_uncertain=True,
        fallbacks={"Expenses.dining": "second"},
    )
    assert warm.decide.map([MEAL], details=True)[0].output.cached


def test_concurrent_operation_cannot_take_reserved_capacity():
    started, release = Event(), Event()

    class Slow(DecisionAdapter):
        def invoke(self, request):
            started.set()
            assert release.wait(5)
            return Reply(key=request.key, value=True)

    class Client(AI):
        def adapters(self):
            return {"slow": Slow("v1")}

    ai = Client(decision_model="slow", concurrency=1, max_requests=2)
    with ThreadPoolExecutor(1) as workers:
        batch = workers.submit(ai.decide.map, [MEAL, replace(MEAL, identity="opaque-2")])
        try:
            assert started.wait(5)
            with pytest.raises(BudgetExceeded):
                ai.label("other", ["a"], model="fixture:decisions-v1")
        finally:
            release.set()
        assert len(batch.result()) == 2
    assert ai.stats.calls == 2


def test_asset_metadata_separates_rows_results_and_attempts(client):
    cls, _ = client
    ai = cls(retries=1, field_models={"Expenses.dining": "offline"})

    @dg.asset
    def report():
        results = ai.decide.map(expenses(), on_error="record", details=True).outputs()
        return [r.error for r in results]

    run = dg.materialize_to_memory([report])
    assert run.output_for_node("report") == [None] * 4 + ["TransientError"] * 3
    data = {
        k: v.value for k, v in run.asset_materializations_for_node("report")[0].metadata.items()
    }
    assert data["ai/inputs"] == 4 and data["ai/outputs"] == 7
    assert data["ai/model_calls"] == data["ai/decisions"] == 10
    assert data["ai/errors"] == 6 and data["ai/unresolved"] == 0
    for secret in ("birthday", "opaque", "provider secret", BUSINESS):
        assert secret not in str(data) + str(ai.trace)


def test_default_failure_releases_unspent_capacity(client):
    cls, _ = client
    ai = cls(max_requests=3, retries=1)
    with pytest.raises(InvalidResponse):
        ai.decide.map([replace(MEAL, question="Malformed?")], details=True)
    assert ai.stats.calls == 1
    ai.label("after", ["a"], model="fixture:decisions-v1")
    assert ai.stats.calls == 2


def test_mixed_question_input_cannot_be_sent_as_a_plain_dataclass(client):
    cls, calls = client
    with pytest.raises(ConfigurationError, match="shared question"):
        cls().decide(MEAL, BUSINESS)
    assert not calls


def test_mapped_context_never_serializes_decision_identity():
    ai = AI(llm="fixture:text-v1")
    with pytest.raises(ConfigurationError, match="evidence"):
        ai.prompt.map([MEAL.evidence, MEAL], instructions="Write a title")
    assert ai.stats.calls == 0


class Review(BaseModel):
    check: DecisionInput


@pytest.mark.parametrize(
    "run",
    [
        lambda ai: ai.prompt([MEAL], instructions="Write a title"),
        lambda ai: ai.prompt.map(["good", {"row": MEAL}], instructions="Write a title"),
        lambda ai: ai.sample(int, context=Review(check=MEAL)),
        lambda ai: ai.decide(Review(check=MEAL), BUSINESS),
        lambda ai: ai.decide.map([{"item": "tea"}, Review(check=MEAL)], BUSINESS),
    ],
)
def test_nested_decisions_never_send_local_metadata(run):
    ai = AI(llm="fixture:text-v1", decision_model="fixture:decisions-v1")
    with pytest.raises(ConfigurationError, match="evidence"):
        run(ai)
    assert ai.stats.calls == 0
