import json

import pytest

from dagster_ai import AI, ConfigurationError, Source, chunk, pack, retrieve

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_retrieval_with_budget_and_evidence():
    ai = AI(embedding_model="fixture:tickets-v1")
    source = Source(id="t", version="1", text="Billing history ☕\nPricing and security\nNo topic")
    vectors = ai.embed.map(chunk(source)).outputs()
    query = ai.embed("past invoices", input_type="query")
    hits = retrieve(query, vectors + vectors, [source])
    assert len(hits) == 1
    hit = hits[0]
    assert hit.text == source.text[hit.start : hit.end] == "Billing history ☕"
    assert hit.score == pytest.approx(1.0)
    packed = pack(hits * 2, max_bytes=500)
    assert json.loads(packed) == [
        {"source_id": "t", "version": "1", "start": 0, "end": 17, "text": hit.text}
    ]
    assert pack(hits, max_bytes=len(packed.encode()) - 1) == "[]"
    assert retrieve(ai.embed("unknown", input_type="query"), vectors, [source]) == []
    with pytest.raises(ConfigurationError):
        pack([hit, hit.model_copy(update={"account": "other"})], max_bytes=500)
    with pytest.raises(ConfigurationError):
        retrieve(vectors[0], vectors, [source])


@pytest.mark.parametrize(
    "change", [{"text": "different"}, {"version": "2"}, {"account": "y"}, {"id": "u"}]
)
def test_stale_and_foreign_sources(change):
    ai = AI(embedding_model="fixture:tickets-v1")
    source = Source(id="t", version="1", text="billing")
    vector = ai.embed(source)
    query = ai.embed("invoices", input_type="query")
    with pytest.raises(ConfigurationError):
        retrieve(query, [vector], [source.model_copy(update=change)])
    with pytest.raises(ConfigurationError):
        retrieve(query, [vector.model_copy(update={"space": "other"})], [source])
