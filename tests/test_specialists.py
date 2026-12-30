import base64
import json
from types import SimpleNamespace

import dagster as dg
import httpx2
import pytest
from pydantic import BaseModel, Field
from pydantic_ai import models

from dagster_ai import (
    AI,
    Adapter,
    BudgetExceeded,
    ConfigurationError,
    Estimate,
    Image,
    InvalidResponse,
    Passage,
    Reply,
    Source,
    TransientError,
    Unresolved,
    pack,
    rank,
)
from dagster_ai.models import native
from dagster_ai.models.local import SeasonalNaive, TimesFM
from dagster_ai.ops import estimate, forecast, locate, parse, segment, track

pytestmark = pytest.mark.usefixtures("test_bindings")


FIXTURE = "fixture:specialists-v1"
CLAIRIC = "cloudflare:@cf/cloudflare/clairic"
DECIDER = "perplexity:pplx-decider-v1.3"
RANKER = "cohere:rerank-v5.0-fast"
JEV = "typesafe:jev-1.14.0"
OCR = "mistral:mistral-ocr-4-1"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aZ3cAAAAASUVORK5CYII="
)


def test_positions_distinguish_repeated_text():
    source = Source.local("🙂 net 30, net 30")
    first, second = locate(source, "net 30", model=FIXTURE)
    assert first.start == 2
    assert second == source.cite_at(10, 16)
    assert second.verify(source)
    assert not second.verify(source.model_copy(update={"version": "2"}))
    assert not second.model_copy(update={"start": 3}).verify(source)
    with pytest.raises(Unresolved):
        source.cite("net 30")


def test_locate_preserves_empty_groups():
    ai = AI(models=[FIXTURE])
    sources = [Source.local("one"), Source.local("two one"), Source.local("two")]
    groups = ai.locate.map(sources, "one").outputs()
    assert [len(group) for group in groups] == [1, 1, 0]
    assert ai.locate(sources, "one") == [groups[0][0], groups[1][0]]
    assert ai.stats.hits == 3


def test_ranking_returns_original_passages_even_on_cached_reads():
    one = Passage(
        text="pricing", start=0, end=7, source_id="a", version="1", score=0.6, account="a"
    )
    two = one.model_copy(update={"source_id": "b"})
    ai = AI(models=[FIXTURE], account="a")
    details = ai.rank([one, two], query="pricing", details=True)
    assert [r.index for r in details] == [0, 1]
    assert details[1].item is two and details[1].score == 1
    copy = two.model_copy(update={"score": 0.9})
    best = ai.rank([one, copy], query="pricing")
    assert ai.stats.hits == 1 and best[1] is copy
    assert json.loads(pack(best, max_bytes=400))[1]["source_id"] == "b"
    ai.rank([two, one], query="pricing")
    assert ai.stats.calls == 2
    with pytest.raises(ConfigurationError, match="account"):
        ai.rank([one, two.model_copy(update={"account": "x"})], query="pricing")


def test_empty_rankings_are_free():
    assert rank([], query="security", max_requests=0) == []


def test_rank_map_keeps_empty_groups_and_each_groups_original_objects():
    one = Passage(text="tax", start=0, end=3, source_id="a", version="1", score=0.6, account="a")
    other = one.model_copy(update={"score": 0.8})
    ai = AI(models=[FIXTURE], max_requests=1)
    left, empty, right = ai.rank.map([[one], [], [other]], query="tax", details=True).outputs()
    assert left[0].item is one and right[0].item is other
    assert empty == []
    assert ai.stats.calls == 1


def test_estimate_batch():
    assert isinstance(estimate(["a", "b"], "Days to pay", bounds=(0, 100), model=FIXTURE), Estimate)
    result = estimate.map(
        ["invoice a", "invoice b"], "Days to pay", bounds=(0, 100), model=FIXTURE
    ).outputs()
    assert result == [Estimate(p10=21, median=30, p90=38)] * 2
    with pytest.raises(InvalidResponse):
        estimate("invoice", "Days to pay", bounds=(0, 10), model=FIXTURE)


class Seasonal(AI):
    def adapters(self):
        return {"weekly": SeasonalNaive("v1", period=2)}


@pytest.mark.parametrize(
    "name,values,args,options",
    [
        ("estimate", ["first", "second"], ("Days",), {"bounds": (0, 100)}),
        ("forecast", [[1, 2], [3, 4]], (), {"horizon": 3}),
        ("locate", ["new terms", "text"], ("terms",), {}),
        ("locate", [Image(b"a"), Image(b"b")], ("car",), {}),
        ("parse", [b"%PDF-a", b"%PDF-b"], (), {}),
        ("rank", [["one", "two"], ["two", "one"]], (), {"query": "two"}),
        ("segment", [Image(b"a"), Image(b"b")], ("car",), {}),
        ("track", [[Image(b"a")], [Image(b"a"), Image(b"b")]], ("car",), {}),
    ],
)
def test_specialist_mapping(name, values, args, options):
    settings = {"models": [FIXTURE, "weekly"]}
    client = Seasonal(**settings)
    op = getattr(client, name)
    standalone = getattr(Seasonal, name)
    expected = [op(value, *args, **options) for value in values]
    assert op.map({42: values[0], 41: values[1]}, *args, **options) == {
        42: expected[0],
        41: expected[1],
    }
    assert standalone.map({}, *args, **settings, **options) == {}
    assert op.map(iter(values), *args, **options).outputs() == expected
    assert client.stats.calls == 2
    assert standalone.map([], *args, **settings, **options).outputs() == []
    assert standalone.map(values, *args, **settings, **options).outputs() == expected
    limited = Seasonal(**settings, max_requests=1)
    with pytest.raises(BudgetExceeded, match="request"):
        getattr(limited, name).map(values, *args, **options)
    assert limited.stats.calls == 1


def test_timesfm_batches_uncached_histories_and_restores_each_key():
    calls = []

    class Engine:
        def predict_batch(self, series, *, horizon, return_quantiles):
            calls.append(([s.tolist() for s in series], horizon, return_quantiles))
            return [SimpleNamespace(forecast=s[-horizon:]) for s in series]

    class Client(AI):
        def adapters(self):
            return {"demand": TimesFM("weights", engine=Engine())}

    ai = Client(models=["demand"], max_requests=2)
    histories = {"east": [1, 2], "west": [3, 4], "south": [1, 2]}
    assert ai.forecast.map(histories, horizon=1) == {"east": [2.0], "west": [4.0], "south": [2.0]}
    assert ai.stats.calls == 1
    assert ai.forecast.map([[3, 4], [5, 6]], horizon=1).outputs() == [[4.0], [6.0]]
    assert calls == [([[1, 2], [3, 4]], 1, False), ([[5, 6]], 1, False)]
    assert ai.stats.calls == 2 and ai.stats.hits == 1


def test_timesfm_rejects_incomplete_batch_without_cache_writes():
    class Engine:
        def predict_batch(self, series, **kwargs):
            return [SimpleNamespace(forecast=series[0][-1:])]

    class Client(AI):
        def adapters(self):
            return {"demand": TimesFM("weights", engine=Engine())}

    ai = Client(models=["demand"])
    for _ in range(2):
        with pytest.raises(InvalidResponse, match="one forecast"):
            ai.forecast.map([[1, 2], [3, 4]], horizon=1)
    assert ai.stats.calls == 2 and not ai.stats.hits


def test_forecast_is_one_series():
    ai = Seasonal(models=["weekly"])
    assert ai.forecast([4, 10, 8], horizon=3) == [10.0, 8.0, 10.0]
    assert ai.stats.calls == 1
    with pytest.raises(ConfigurationError):
        forecast([1, float("nan")], horizon=2)
    with pytest.raises(BudgetExceeded):
        ai.with_limits(max_rows=3).forecast([1, 2], horizon=4)


def test_document_composition():
    document = parse(b"%PDF-1.7 test", model=FIXTURE, account="demo")
    assert document.source.account == "demo"
    assert locate(document.source, "Net 30", model=FIXTURE)[0].verify(document.source)


def test_image_and_track_types():
    image = Image(PNG)
    assert locate(image, "car", model=FIXTURE).right == 0.5
    mask = segment(image, "car", model=FIXTURE)[0]
    assert track([image, image], "car", model=FIXTURE)[0].frames == [mask, mask]


@pytest.mark.parametrize(
    "call",
    [
        lambda ai: ai.parse(b"%PDF-test"),
        lambda ai: ai.locate(Image(PNG), "sign"),
        lambda ai: ai.segment(Image(PNG), "sign"),
        lambda ai: ai.track([Image(PNG)], "sign"),
    ],
)
def test_media_rejects_text_only_guard(call):
    ai = AI(models=[FIXTURE], require_redaction=True)
    with pytest.raises(ConfigurationError, match="redaction"):
        call(ai)
    assert ai.stats.calls == 0


@pytest.mark.parametrize(
    ("call", "bad"),
    [
        (lambda ai: ai.locate("abc", "a"), [dict(text="b", start=0, end=1)]),
        (lambda ai: ai.locate("abc", "a"), [dict(text="a", start=-3, end=1)]),
        (lambda ai: ai.locate(Image(PNG), "bus"), dict(left=0, top=1, right=1, bottom=0)),
        (lambda ai: ai.rank(["a", "b"], query="a"), [dict(index=1, score=1)] * 2),
        (lambda ai: ai.rank(["a"], query="a"), [dict(index=True, score=1)]),
        (lambda ai: ai.estimate("a", "cost", bounds=(0, 50)), dict(p10=21, median=12, p90=44)),
        (lambda ai: ai.forecast([1, 2], horizon=3), [2, 2]),
        (lambda ai: ai.parse(b"%PDF-test"), [dict(index=1, markdown="hi")]),
        (lambda ai: ai.segment(Image(PNG), "bus"), [dict(width=2, height=1, runs=[[0, 3]])]),
        (lambda ai: ai.track([Image(PNG)], "bus"), [dict(id=2, frames=[None])]),
    ],
)
def test_bad_replies_never_cached(call, bad):
    class Broken(Adapter):
        capabilities = frozenset(
            {"locate", "box", "rank", "estimate", "forecast", "parse", "segment", "track"}
        )

        def invoke(self, request):
            return Reply(key=request.key, value=bad)

    class Client(AI):
        def adapters(self):
            return {"broken": Broken("1")}

    ai = Client(models=["broken", FIXTURE])
    for _ in range(2):
        with pytest.raises(InvalidResponse):
            call(ai)
    assert ai.stats.requests == {"broken": 2}


@pytest.fixture
def wire(monkeypatch, offline_models):
    requests = []
    replies = []

    async def send(self, request, **kw):
        body = request.content
        if request.headers["Content-Type"].startswith("multipart/"):
            assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
            body = body.split(b"\r\n\r\n", 1)[1].split(b"\r\n--", 1)[0]
        requests.append((str(request.url), json.loads(body)))
        response = replies.pop(0)
        return httpx2.Response(
            response if isinstance(response, int) else 200, json=response, request=request
        )

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    for key in [
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "MISTRAL_API_KEY",
        "TYPESAFE_API_KEY",
        "COHERE_API_KEY",
        "PERPLEXITY_API_KEY",
    ]:
        monkeypatch.setenv(key, "fake")
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai")
    ids = [JEV, CLAIRIC, DECIDER, RANKER, OCR]
    with models.override_allow_model_requests(True):
        yield AI(models=ids, allow_external=True, allowed_models=ids), requests, replies


def test_decider_native_spans(wire):
    ai, requests, replies = wire
    replies.append(
        {
            "model": "pplx-decider-v1.3",
            "answers": {
                "q": {
                    "type": "locate",
                    "spans": [{"text": "ABC", "start": 2, "end": 5, "score": 0.86}],
                }
            },
            "usage": {"input_tokens": 30, "output_tokens": 2},
        }
    )
    assert ai.locate("🙂 ABC", "code")[0].start == 2
    assert requests == [
        (
            "https://api.perplexity.ai/v1/decisions",
            {
                "model": "pplx-decider-v1.3",
                "state": "🙂 ABC",
                "questions": {"q": {"type": "locate", "instructions": "code"}},
            },
        )
    ]
    assert ai.stats.tokens == 32 and ai.stats.estimated_cost == pytest.approx(30 * 0.02e-6)


def test_cohere_joint_request(wire):
    ai, requests, replies = wire
    replies.append(
        {
            "results": [{"index": 1, "relevance_score": 0.95}],
            "meta": {"billed_units": {"input_tokens": 192}},
        }
    )
    assert ai.rank(["first", "second"], query="target", k=1, model=RANKER) == ["second"]
    assert requests == [
        (
            "https://api.cohere.com/v2/rerank",
            {
                "model": "rerank-v5.0-fast",
                "query": "target",
                "documents": ["first", "second"],
                "top_n": 1,
            },
        )
    ]
    assert ai.stats.tokens == 192 and ai.stats.estimated_cost == pytest.approx(192 * 0.02e-6)


def test_mistral_ocr(wire):
    ai, requests, replies = wire
    replies.append({"pages": [{"index": 0, "markdown": "A"}, {"index": 1, "markdown": "B"}]})
    assert ai.parse(b"%PDF-test").source.text == "A\n\nB"
    assert requests[0][1]["document"]["document_url"].startswith("data:application/pdf;base64,")
    # OCR is billed by the page: $4 per thousand.
    assert ai.stats.estimated_cost == pytest.approx(0.008)


def test_jev_image_request(wire):
    ai, requests, replies = wire
    replies.append(
        {
            "model": "jev-1.14.0",
            "usage": {"input_tokens": 2, "output_tokens": 0},
            "answers": {
                "q": {
                    "type": "box",
                    "box": {"left": 0, "right": 1, "top": 0, "bottom": 1},
                    "confidence": 0.9,
                }
            },
        }
    )
    assert ai.locate(Image(PNG), "bus").bottom == 1
    assert requests[0][1]["questions"]["q"]["type"] == "box"
    assert ai.stats.estimated_cost == pytest.approx(2 * 0.042e-6)


def test_clairic_fields_and_decisions(wire):
    class Invoice(BaseModel):
        vendor: str
        number: str | None
        paid: bool = Field(description="Paid?")

    ai, requests, replies = wire
    replies.extend(
        [
            {
                "success": True,
                "result": {
                    "answers": {
                        "vendor": {"type": "text", "value": "Acme"},
                        "number": {"type": "text", "value": None, "guess": "22"},
                    }
                },
            },
            {
                "model": "jev-1.14.0",
                "answers": {"q": {"type": "noul", "noul": 0.01}},
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        ]
    )
    assert ai.cast("Acme", Invoice) == Invoice(vendor="Acme", number=None, paid=False)
    assert requests[0][0].endswith("/accounts/fake/ai/run/@cf/cloudflare/clairic")
    assert set(requests[0][1]["fields"]) == {"number", "vendor"}
    assert [row["operation"] for row in ai.trace] == ["fields", "decide"]


def test_clairic_quantiles(wire):
    ai, requests, replies = wire
    replies.append(
        {
            "success": True,
            "result": {
                "answers": {
                    "prediction": {
                        "type": "estimate",
                        "value": 30,
                        "p10": 21,
                        "median": 30,
                        "p90": 38,
                    }
                }
            },
        }
    )
    assert ai.estimate("Invoice", "days", bounds=(0, 120)).p90 == 38
    assert requests[0][1]["fields"]["prediction"] == {
        "type": "estimate",
        "instructions": "days",
        "min": 0,
        "max": 120,
    }


def test_clairic_rejects_truncation(wire):
    ai, _, replies = wire
    replies.append({"success": True, "result": {"truncated": True, "answers": {}}})
    with pytest.raises(InvalidResponse, match="incomplete"):
        ai.cast("price", float)


def test_transient_retries_same_provider(wire):
    ai, requests, replies = wire
    replies.extend([429, 503])
    with pytest.raises(TransientError):
        AI(
            models=[DECIDER, FIXTURE],
            retries=1,
            allow_external=True,
            allowed_models=[DECIDER, FIXTURE],
        ).locate("x", "phrase")
    assert len(requests) == 2


def test_ordered_resources_in_dagster():
    @dg.asset
    def clauses(ai: AI):
        return ai.locate("Net 30", "Net 30")

    ai = AI(models=["fixture:decisions-v1", FIXTURE])
    result = dg.materialize_to_memory([clauses], resources={"ai": ai})
    metadata = result.asset_materializations_for_node("clauses")[0].metadata
    assert metadata["ai/operations"].value == "locate"
    assert metadata["ai/model_calls"].value == 1


def test_missing_extra_stops_before_dispatch(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)
    ids = [JEV, FIXTURE]
    ai = AI(models=ids, allow_external=True, allowed_models=ids)
    with pytest.raises(ConfigurationError, match=r"dagster-ai\[typesafe\]"):
        ai.locate(Image(PNG), "parcel")
    assert ai.stats.calls == 0
    assert ai.locate("payment terms", "terms")[0].quote == "terms"


def test_cached_ranking_does_not_require_credentials(wire, monkeypatch):
    ai, requests, replies = wire
    ai = AI(models=[RANKER], allow_external=True, allowed_models=[RANKER])
    replies.append({"results": [{"index": 0, "relevance_score": 0.95}]})
    assert ai.rank(["A"], query="q") == ["A"]
    monkeypatch.delenv("COHERE_API_KEY")
    assert ai.rank(["A"], query="q", details=True)[0].score == 0.95
    assert ai.stats.hits == 1 and len(requests) == 1
    with pytest.raises(ConfigurationError, match="COHERE_API_KEY"):
        ai.rank(["B"], query="q")


@pytest.mark.parametrize("model", [JEV, CLAIRIC, DECIDER, RANKER, OCR])
def test_specialists_have_a_listed_price(model):
    adapter = native(model, "box" if model == JEV else "")
    assert adapter is not None and adapter.priced()


def test_models_on_your_own_hardware_cost_nothing():
    ai = Seasonal(models=["weekly"], max_cost=0)
    assert ai.forecast([1, 2], horizon=2) == [1, 2]
    assert ai.stats.estimated_cost == 0
