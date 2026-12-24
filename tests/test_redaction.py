"""Verify the privacy boundary with synthetic values and recording adapters."""

import json
from dataclasses import asdict

import dagster as dg
import pytest
from pydantic import BaseModel, Field

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    Embedder,
    Generator,
    Reply,
    SensitiveDataError,
    Source,
    TransientError,
    chunk,
    redact,
    retrieve,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Contact a.b+tag@example.org.", "Contact [EMAIL]."),
        ("a@example.org, b@support.example.org", "[EMAIL], [EMAIL]"),
        ("Call (202) 555-0147 ext 2.", "Call [PHONE]."),
        ("202-555-0148 202-555-0149", "[PHONE] [PHONE]"),
        ("+44 20 7946 0958", "[PHONE]"),
        ("+12025550147", "[PHONE]"),
        ("ID 123-45-6789.", "ID [SSN]."),
        ("4111 1111 1111 1111", "[CARD]"),
        ("Payment 378282246310005", "Payment [CARD]"),
        ("Invoice 4111111111111112", "Invoice 4111111111111112"),
        ("Order 124 on 2026-12-12 for $20", "Order 124 on 2026-12-12 for $20"),
        ("Authorization: Bearer synthetic.TEST-123", "Authorization: [SECRET]"),
        ('password="test only"', "[SECRET]"),
        ('{"api_key": "fake-token"}', "{[SECRET]}"),
        ("access_token=secret&n=1", "[SECRET]&n=1"),
        ("", ""),
        ("Already [PHONE] and [EMAIL].", "Already [PHONE] and [EMAIL]."),
    ],
)
def test_local_patterns(value, expected):
    assert redact(value) == expected
    assert redact(expected) == expected


def test_terms_are_literal_and_overlapping_matches_are_masked():
    result = redact("Pat+1@example.org works on A.B and axb", terms=["PAT+1", "a.b"])
    assert result == "[EMAIL] works on [PRIVATE] and axb"
    assert redact("Hello Red Fox", terms=["Red F", "Fox"]) == "Hello [PRIVATE]"
    assert redact("ababa", terms=["aba"]) == "[PRIVATE]"


def test_local_batch_ignores_models_and_leaves_no_store(tmp_path):
    path = tmp_path / "cache"
    ai = AI(cache_path=str(path), max_requests=0)
    assert ai.redact.map(iter(["x", "a@example.org"])).outputs() == ["x", "[EMAIL]"]
    assert not path.exists()
    assert ai.redact.map([]).outputs() == []
    assert ai.stats.calls == 0 and ai.trace == []


@pytest.mark.parametrize("terms", ["Bob", [""], [False]])
def test_bad_terms_rejected(terms):
    with pytest.raises(ConfigurationError):
        redact("name", terms=terms)


def test_input_limits():
    with pytest.raises(BudgetExceeded):
        AI(max_bytes=2).redact("☕")
    with pytest.raises(BudgetExceeded):
        AI(max_rows=1).redact.map(["a", "b"])
    with pytest.raises(ConfigurationError):
        AI().redact({"email": "unsafe@example.org"})


def test_changed_source_has_its_own_coordinates():
    raw = Source(id="t1", account="internal", version="1", text="a@example.org billing history")
    ai = AI(account="internal", embedding_model="fixture:tickets-v1", require_redaction=True)
    clean = ai.redact(raw)
    assert clean.id == raw.id and clean.account == raw.account and clean.version != raw.version
    assert clean.text == "[EMAIL] billing history" and raw.text.startswith("a@example")
    assert clean == ai.redact(raw) == ai.redact(clean)
    assert clean.cite("billing").verify(clean) and not clean.cite("billing").verify(raw)
    document = ai.embed(clean)
    query = ai.embed("past invoices", input_type="query")
    assert retrieve(query, [document], [clean])[0].text == clean.text
    with pytest.raises(ConfigurationError):
        retrieve(query, [document], [raw])


def test_account_and_sensitive_source_ids_cannot_be_rewritten():
    source = Source(id="a@example.org", account="client", version="1", text="ticket")
    with pytest.raises(ConfigurationError):
        AI(account="other").redact(source)
    with pytest.raises(SensitiveDataError):
        redact(source)
    with pytest.raises(SensitiveDataError):
        AI(require_redaction=True, llm="fixture:text-v1").extract(source, int)


@pytest.fixture
def recording(tmp_path):
    calls = []

    class Local(DecisionAdapter):
        capabilities = DecisionAdapter.capabilities | {"score"}

        def invoke(self, request):
            calls.append(request)
            if self.revision == "fail":
                raise TransientError("a@example.org")
            return Reply(key=request.key, value=0.98)

    class Writer(Generator):
        def invoke(self, request):
            calls.append(request)
            text = "a@example.org" if self.revision == "unsafe" else "billing"
            return Reply(key=request.key, value=[{"value": text}])

    class Vectors(Embedder):
        def invoke(self, request):
            calls.append(request)
            return Reply(key=request.key, value=[0.1, 0.2])

    class Guarded(AI):
        def adapters(self):
            return {
                "write": Writer("ok"),
                "leak": Writer("unsafe"),
                "judge": Local("ok"),
                "fallback": Local("fail"),
                "vectors": Vectors("v1"),
            }

        def sensitive_terms(self):
            return ["Project Quartz"]

    path = tmp_path / "private.sqlite"
    ai = Guarded(
        llm="write",
        embedding_model="vectors",
        decision_model="judge",
        require_redaction=True,
        cache_path=str(path),
    )
    return ai, calls, path


@pytest.mark.parametrize(
    "dispatch",
    [
        lambda ai: ai.embed.map(["ok", "a@example.org"]),
        lambda ai: ai.embed.map(chunk("a@example.org", size=3)),
        lambda ai: ai.summarize("202-555-0147"),
        lambda ai: ai.summarize("text", instructions="send it to a@example.org"),
        lambda ai: ai.decide("Project Quartz", "ok?", model="fallback", fallback="judge"),
        lambda ai: ai.classify("text", ["a@example.org", "other"]),
        lambda ai: ai.label("a@example.org", ["billing"]),
        lambda ai: ai.score("text", ["Project Quartz", "other"]),
        lambda ai: ai.extract("abc", str, instructions="a@example.org"),
    ],
)
def test_guard_blocks_before_dispatch(recording, dispatch):
    ai, calls, _ = recording
    with pytest.raises(SensitiveDataError) as exc:
        dispatch(ai)
    assert calls == [] and ai.trace == [] and ai.stats.calls == 0
    assert "a@example.org" not in str(exc.value)


def test_decision_checks_only_the_supplied_projection(recording):
    ai, calls, _ = recording

    class Detail(BaseModel):
        email: str

    class Ticket(BaseModel):
        assigned: Detail
        subject: str

    class Reviewed(Ticket):
        done: bool = Field(description="Resolved?")

    ticket = Ticket(assigned=Detail(email="a@example.org"), subject="billing")
    with pytest.raises(SensitiveDataError):
        ai.decide(ticket, question="Resolved?")
    assert not calls
    done = ai.decide(ticket.model_dump(include={"subject"}), question="Resolved?")
    row = Reviewed(**ticket.model_dump(), done=done)
    assert row.done and row.assigned == ticket.assigned
    assert calls[0].state == {"subject": "billing"}


def test_all_adapters_and_fallback_see_only_masked_input(recording):
    ai, calls, path = recording
    raw = "Project Quartz billing a@example.org"
    clean = ai.redact(raw)
    assert clean == "[PRIVATE] billing [EMAIL]"
    ai.decide(clean, "Resolved?", model="fallback", fallback="judge")
    ai.summarize(clean)
    ai.embed(clean)
    assert len(calls) == 4
    assert all(request.state["text"] == clean for request in calls)
    for secret in ("Project Quartz", "a@example.org"):
        assert secret not in json.dumps([asdict(r) for r in calls])
        assert secret not in str(ai.trace)
        assert secret.encode() not in path.read_bytes()


def test_guard_rejects_model_output_before_it_is_cached(recording):
    ai, calls, path = recording
    for _ in range(2):
        with pytest.raises(SensitiveDataError) as exc:
            ai.summarize("clean", model="leak")
        assert "a@example.org" not in str(exc.value)
    assert len(calls) == 2 and ai.stats.hits == 0
    assert b"a@example.org" not in path.read_bytes()


def test_guard_rechecks_cached_responses(recording):
    ai, calls, _ = recording
    other = type(ai)(llm="leak", cache_path=ai.cache_path)
    assert other.summarize("ok") == "a@example.org"
    with pytest.raises(SensitiveDataError):
        ai.summarize("ok", model="leak")
    assert len(calls) == 1 and ai.stats.hits == 1


def test_dagster_event_contains_counts_only():
    @dg.asset
    def sanitized(ai: AI):
        a = redact("pat@example.org")
        b = ai.redact("202-555-0147 pat@example.org")
        return [a, b]

    run = dg.materialize_to_memory([sanitized], resources={"ai": AI()})
    meta = {
        k: v.value for k, v in run.asset_materializations_for_node("sanitized")[0].metadata.items()
    }
    assert meta["ai/redactions"] == 3
    assert meta["ai/redactions_by_type"] == {"EMAIL": 2, "PHONE": 1}
    assert meta["ai/model_calls"] == meta["ai/tokens"] == 0
    assert "pat@example.org" not in str(meta) and "202-555-0147" not in str(meta)
