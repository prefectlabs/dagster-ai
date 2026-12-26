import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from dagster_ai import (
    AI,
    BudgetExceeded,
    Citation,
    ConfigurationError,
    InvalidResponse,
    Source,
    Unresolved,
)
from dagster_ai.models.calon import CalOnEvents
from dagster_ai.models.gliner2 import GLiNER2Relations


class Purchase(BaseModel):
    buyer: str
    target: str
    evidence: Citation


class Hiring(BaseModel):
    employer: str
    employee: str = Field(description="the person hired")


def span(text, word, start=0):
    i = text.index(word, start)
    return {"text": word, "start": i, "end": i + len(word)}


class Relations:
    def __init__(self):
        self.calls = []

    def batch_extract_relations(self, texts, relations, *, batch_size, include_spans):
        assert relations == ["acquired"] and include_spans and len(texts) <= batch_size
        self.calls.append(texts)
        results = []
        for text in texts:
            pairs = [
                {"head": span(text, "A", i), "tail": span(text, "B", i)}
                for i in range(len(text))
                if text.startswith("A acquired B", i)
            ]
            results.append({"relation_extraction": {"acquired": pairs}})
        return results


def client(engine, **settings):
    class News(AI):
        def adapters(self):
            return {
                "deals": GLiNER2Relations(
                    "v1",
                    engine=engine,
                    relation="acquired",
                    output=Purchase,
                    head="buyer",
                    tail="target",
                    batch_size=2,
                )
            }

    return News(models=["deals"], **settings)


def test_batched_relations_preserve_occurrences_keys_and_misses():
    engine = Relations()
    ai = client(engine, concurrency=1)
    text = "A acquired B. A acquired B."
    docs = {"one": text, "two": "No deal", "three": text, "four": "A acquired B!"}
    results = ai.extract.map(docs, Purchase)
    assert list(results) == list(docs)
    assert results["one"] == results["three"]
    assert results["two"] == []
    assert [(x.buyer, x.target, x.evidence.start) for x in results["one"]] == [
        ("A", "B", 0),
        ("A", "B", 14),
    ]
    assert all(x.evidence.verify(Source.local(text)) for x in results["one"])
    assert engine.calls == [[text, "No deal"], ["A acquired B!"]]
    assert ai.extract.map([text, "new"], Purchase).outputs() == [results["one"], []]
    assert engine.calls[-1] == ["new"]
    assert ai.stats.hits == 1


def test_request_limit_counts_batched_inference():
    engine = Relations()
    with pytest.raises(BudgetExceeded):
        client(engine, max_requests=1, concurrency=1).extract.map(["a", "b", "c"], Purchase)
    assert len(engine.calls) == 1


def test_route_by_record_type():
    engine = Relations()
    ai = client(engine)

    class Other(Purchase):
        pass

    with pytest.raises(ConfigurationError, match="Purchase"):
        ai.extract("A acquired B", Other, model="deals")
    with pytest.raises(ConfigurationError, match="instructions"):
        ai.extract("A acquired B", Purchase, instructions="only last year")
    assert not engine.calls
    ordered = ai.model_copy(update={"models": ["deals", "openai:gpt-4o-mini"]})
    assert ordered.plan(Other)[0]["model"] == "openai:gpt-4o-mini"
    assert ordered.plan(Purchase)[0]["model"] == "deals"


def test_invalid_span_never_cached():
    def bad(texts, relations, **kwargs):
        return [
            {
                "relation_extraction": {
                    "acquired": [
                        {"head": span(t, "A"), "tail": {"start": 0, "end": 1, "text": "B"}}
                    ]
                }
            }
            for t in texts
        ]

    ai = client(SimpleNamespace(batch_extract_relations=bad))
    for _ in range(2):
        with pytest.raises(InvalidResponse, match="span"):
            ai.extract("A acquired B", Purchase)
    assert ai.stats.requests == {"deals": 2}


def test_event_roles_and_evidence():
    calls = []

    def predict(*, text, event_types):
        assert event_types["hiring"]["roles"]["employee"] == "the person hired"
        calls.append(text)
        args = [{"role": "employer", **span(text, "ACME")}]
        if "Lee" in text:
            args.append({"role": "employee", **span(text, "Lee")})
        return [{"type": "hiring", "trigger": span(text, "hired"), "arguments": args}]

    class News(AI):
        def adapters(self):
            return {
                "events": CalOnEvents(
                    "v1",
                    engine=SimpleNamespace(extract_events=predict),
                    output=Hiring,
                    event="hiring",
                )
            }

    ai = News(models=["events"])
    doc = "ACME hired Lee."
    assert ai.extract(doc, Hiring) == [Hiring(employer="ACME", employee="Lee")]
    assert (
        ai.extract.map([doc, doc], Hiring).outputs()
        == [[Hiring(employer="ACME", employee="Lee")]] * 2
    )
    assert calls == [doc]
    with pytest.raises(Unresolved, match="missing event role"):
        ai.extract("ACME hired someone.", Hiring)


def test_invalid_batch_limit_before_inference(monkeypatch):
    engine = Relations()
    monkeypatch.setattr(GLiNER2Relations, "batch_limit", lambda self, request: 0)
    with pytest.raises(ConfigurationError, match="batch_limit"):
        client(engine).extract.map(["a", "b"], Purchase)
    assert not engine.calls


def test_missing_engine_method():
    with pytest.raises(ConfigurationError, match="batch_extract_relations"):
        client(object()).extract("A acquired B", Purchase)


def test_base_import_skips_optional_models():
    # A fresh interpreter avoids imports performed during pytest collection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import dagster_ai

for name in ("GLiNER2Relations", "CalOnEvents", "Sam3", "TimesFM", "SeasonalNaive", "Jev"):
    assert not hasattr(dagster_ai, name), name
for module in ("gliner2", "calon", "local"):
    assert f"dagster_ai.models.{module}" not in sys.modules
from dagster_ai.models.gliner2 import GLiNER2Relations
assert "dagster_ai.models.calon" not in sys.modules
from dagster_ai.models.calon import CalOnEvents
assert not {"gliner2", "calon", "torch", "transformers"}.intersection(sys.modules)
""",
        ],
        cwd=Path(__file__).parents[1] / "src",
        check=True,
    )
