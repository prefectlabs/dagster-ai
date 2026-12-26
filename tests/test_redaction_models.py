"""Sensitive data is synthetic. Only local decision adapters run in these tests."""

import json
from types import SimpleNamespace

import dagster as dg
import pytest

from dagster_ai import (
    AI,
    BudgetExceeded,
    ConfigurationError,
    DecisionAdapter,
    Generator,
    InvalidResponse,
    PrivacyFilter,
    Reply,
    Source,
    TransientError,
    redact,
)

pytestmark = pytest.mark.usefixtures("test_bindings")


QUESTION = "Does this line disclose a negotiated discount?"
POLICY = "fixture:discounts-v1"
DETECTOR = "fixture:pii-v1"
TICKET = (
    "Pat Lee needs an invoice. pat@example.com\nWe negotiated a 20% discount.\nSend it by Friday."
)
EXPECTED = "[PERSON] needs an invoice. [EMAIL]\n[PRIVATE]\nSend it by Friday."


def test_two_pass_keeps_untouched_characters_and_never_generates():
    ai = AI(decision_model=POLICY, require_redaction=True, llm="fixture:text-v1")
    assert ai.redact(TICKET, question=QUESTION, detector=DETECTOR) == EXPECTED
    assert ai.stats.requests == {DETECTOR: 1, POLICY: 3}
    assert ai.stats.generations == 0
    assert ai.stats.unresolved == 0


def test_rule_only_default_still_makes_no_requests_with_a_model_configured():
    ai = AI(decision_model=POLICY)
    assert ai.redact(TICKET) == TICKET.replace("pat@example.com", "[EMAIL]")
    assert ai.stats.calls == 0


def test_decision_override_and_standalone():
    assert (
        AI(decision_model="unbound").redact("Discount?", question=QUESTION, model=POLICY)
        == "[PRIVATE]"
    )
    assert redact(TICKET, question=QUESTION, detector=DETECTOR, decision_model=POLICY) == EXPECTED


def test_direct_detection_handles_repeated_spans_and_unicode_offsets():
    texts = ["✅ Pat Lee, 87 Example Way (Pat Lee).", "", "  "]
    assert redact.map(iter(texts), detector=DETECTOR).outputs() == [
        "✅ [PERSON], [ADDRESS] ([PERSON]).",
        "",
        "  ",
    ]


def test_decision_abstention_masks_line_including_whitespace_and_preserves_separators():
    ai = AI(decision_model=POLICY)
    assert ai.redact("Keep.\r\n\r\n  Discount?  \u2028End\n", question=QUESTION) == (
        "Keep.\r\n\r\n[PRIVATE]\u2028End\n"
    )
    assert ai.stats.unresolved == 1
    assert ai.stats.calls == 3


def test_changing_threshold_reuses_probability_and_can_mask_more(tmp_path):
    config = dict(decision_model=POLICY, cache_path=str(tmp_path / "private.db"))
    assert AI(**config).redact("Keep", question=QUESTION) == "Keep"
    ai = AI(**config)
    assert ai.redact("Keep", question=QUESTION, threshold=0.99) == "[PRIVATE]"
    assert ai.stats.hits == ai.stats.unresolved == 1
    assert ai.stats.calls == 0


def test_different_policies_preserve_reusable_detector_output():
    ai = AI(decision_model=POLICY)
    ai.redact(TICKET, question=QUESTION, detector=DETECTOR)
    assert (
        ai.redact(TICKET, question="Private?", detector=DETECTOR)
        == "[PRIVATE]\n[PRIVATE]\n[PRIVATE]"
    )
    assert ai.stats.hits == 1
    assert ai.stats.requests[DETECTOR] == 1


def test_source_identity_and_version_scope():
    ai = AI(decision_model=POLICY)
    row = Source(id="case", version="1", text=TICKET, account="test")
    other = row.model_copy(update={"account": "other"})
    clean, second = ai.redact.map([row, other], detector=DETECTOR, question=QUESTION).outputs()
    assert ai.stats.hits == 0
    assert clean.text == second.text == EXPECTED
    assert clean.id == row.id and clean.version != row.version
    assert clean.cite("Send it").verify(clean)
    assert not clean.cite("Send it").verify(row)
    assert ai.redact(row, detector=DETECTOR, question=QUESTION) == clean
    assert ai.stats.hits == 4


@pytest.mark.parametrize(
    "opts",
    [
        {"model": POLICY},
        {"threshold": 0.99},
        {"question": "  "},
        {"question": QUESTION, "threshold": 0.8},
        {"detector": "fixture:text-v1"},
        {"detector": POLICY},
        {"question": QUESTION, "model": DETECTOR},
        {"question": QUESTION, "model": "fixture:text-v1"},
    ],
)
def test_rejects_invalid_configuration_without_calls(opts):
    ai = AI(decision_model=POLICY)
    with pytest.raises(ConfigurationError):
        ai.redact(TICKET, **opts)
    assert ai.stats.calls == 0


@pytest.mark.parametrize("limit", [{"max_rows": 2}, {"max_requests": 3}])
def test_line_and_detector_limits(limit):
    ai = AI(decision_model=POLICY, **limit)
    with pytest.raises(BudgetExceeded):
        ai.redact(TICKET, detector=DETECTOR, question=QUESTION)
    assert ai.stats.calls == limit.get("max_requests", 0)


def test_external_decision_denied_before_local_detector_dispatch():
    class Remote(DecisionAdapter):
        external = True

    class Client(AI):
        def adapters(self):
            return {"remote": Remote("v1")}

    ai = Client(allow_external=True, allowed_models=["remote", DETECTOR], decision_model="remote")
    with pytest.raises(ConfigurationError, match="local"):
        ai.redact(TICKET, question=QUESTION, detector=DETECTOR)
    assert ai.stats.calls == 0


def test_decision_miss_cannot_reverse_rules_or_detector(tmp_path):
    calls = []

    class Miss(DecisionAdapter):
        def invoke(self, request):
            calls.append(request.state["text"])
            return Reply(key=request.key, value=False)

    class Client(AI):
        def adapters(self):
            return {"miss": Miss("v1")}

    path = tmp_path / "private.db"
    ai = Client(cache_path=str(path), decision_model="miss")
    result = ai.redact(
        "Pat Lee, Project Quartz, pat@example.com",
        terms=["Project Quartz"],
        question=QUESTION,
        detector=DETECTOR,
    )
    assert result == "[PERSON], [PRIVATE], [EMAIL]"
    assert calls == ["Pat Lee, [PRIVATE], [EMAIL]"]
    for secret in ("Pat Lee", "Project Quartz", "pat@example.com"):
        assert secret not in str(ai.trace)
        assert secret.encode() not in path.read_bytes()


def test_no_implicit_llm_when_detector_or_decision_fails(tmp_path):
    class Broken(DecisionAdapter):
        def invoke(self, request):
            raise TransientError(request.state["text"])

    class Client(AI):
        def adapters(self):
            return {"broken": Broken("v1"), "generate": Generator("v1")}

    ai = Client(llm="generate", decision_model="broken", cache_path=str(tmp_path / "cache"))
    with pytest.raises(TransientError) as error:
        ai.redact("Pat Lee", question=QUESTION)
    assert ai.stats.generations == 0
    assert "Pat Lee" not in str(error.value) + str(ai.trace)


def custom_detector(spans, **reply):
    class Local(DecisionAdapter):
        capabilities = frozenset({"detect"})

        def invoke(self, request):
            return Reply(key=request.key, value=spans, **reply)

    class Client(AI):
        def adapters(self):
            return {"detect": Local("v1")}

    return Client()


@pytest.mark.parametrize(
    "spans",
    [
        None,
        "Pat Lee",
        [[0, 7, "Pat Lee"]],
        [[0, 7, "PERSON", "Pat Lee"]],
        [[0, 8, "PERSON"]],
        [[-1, 3, "PERSON"]],
        [[True, 4, "PERSON"]],
        [[1, 1, "PERSON"]],
        [[0, 1, []]],
    ],
)
def test_malformed_detector_output_is_never_cached(spans):
    ai = custom_detector(spans)
    for _ in range(2):
        with pytest.raises(InvalidResponse):
            ai.redact("Pat Lee", detector="detect")
    assert ai.stats.calls == 2 and ai.stats.hits == 0
    assert "Pat Lee" not in str(ai.trace)


def test_reject_echoed_metadata():
    ai = custom_detector([], revision="Pat Lee")
    with pytest.raises(InvalidResponse):
        ai.redact("Pat Lee", detector="detect")
    assert "Pat Lee" not in str(ai.trace)


def test_overlapping_sections_do_not_leave_a_suffix():
    ai = custom_detector([[4, 7, "PRIVATE"], [0, 5, "PERSON"]])
    assert ai.redact("Pat Lee!", detector="detect") == "[PERSON]!"


@pytest.mark.parametrize("mismatch", ["warning", "text", "label", "span", "none"])
def test_openai_privacy_filter_contract_with_local_engine(tmp_path, mismatch):
    class LocalEngine:
        def redact(self, text):
            assert text == "📨 Pat Lee [EMAIL]"
            span = SimpleNamespace(
                label="private_person", start=2, end=9, text="Pat Lee", placeholder="bad"
            )
            result = SimpleNamespace(
                warning=None, text=text, redacted_text="bad", detected_spans=[span]
            )
            if mismatch == "warning":
                result.warning = "changed"
            elif mismatch == "text":
                result.text = "wrong"
            elif mismatch == "label":
                span.label = "Pat Lee"
            elif mismatch == "span":
                span.start = 1
            return result

    class Client(AI):
        def adapters(self):
            return {"opf": PrivacyFilter("local", engine=LocalEngine())}

    path = tmp_path / "opf.db"
    ai = Client(cache_path=str(path))

    def run():
        return ai.redact("📨 Pat Lee pat@example.com", detector="opf")

    if mismatch == "none":
        assert run() == "📨 [PERSON] [EMAIL]"
    else:
        with pytest.raises(InvalidResponse):
            run()
    assert b"Pat Lee" not in path.read_bytes()


def test_metadata_separates_detector_from_line_decisions_and_counts_cache_hits(tmp_path):
    @dg.asset
    def sanitized(ai: AI):
        return ai.redact(TICKET, detector=DETECTOR, question=QUESTION)

    ai = AI(decision_model=POLICY, cache_path=str(tmp_path / "review.db"))
    for cold in (True, False):
        run = dg.materialize_to_memory([sanitized], resources={"ai": ai})
        assert run.output_for_node("sanitized") == EXPECTED
        meta = {
            k: v.value
            for k, v in run.asset_materializations_for_node("sanitized")[0].metadata.items()
            if k.startswith("ai/")
        }
        assert meta["ai/redactions_by_type"] == {"PERSON": 1, "PRIVATE": 1, "EMAIL": 1}
        assert meta["ai/model_calls"] == 4 * int(cold)
        assert meta["ai/decisions"] == 3 * int(cold)
        assert meta["ai/detection_calls"] == int(cold)
        assert meta["ai/generation_calls"] == 0
        assert meta["ai/cache_hits"] == 4 * int(not cold)
        assert meta["ai/inputs"] == meta["ai/outputs"] == 1
        assert "Pat Lee" not in json.dumps(meta)
        assert "20%" not in json.dumps(meta)
