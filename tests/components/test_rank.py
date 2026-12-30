import pytest
from pydantic import ValidationError

from dagster_ai import AI, BudgetExceeded, ConfigurationError, RankComponent

pytestmark = pytest.mark.usefixtures("test_bindings")

RANKER = "fixture:specialists-v1"
ARTICLES = [
    {"id": 1, "title": None},
    {"id": 2, "title": "Billing help"},
    {"id": 3, "title": "Export invoices"},
    {"id": 4, "title": "Export contacts"},
]


def rank(**options):
    base = dict(
        asset_key="matches",
        upstream_asset_key="articles",
        input_column="title",
        query="export invoices",
    )
    return RankComponent(**(base | options))


def test_orders_complete_rows_and_puts_nulls_last(run_component):
    rows, meta = run_component(rank(), AI(models=[RANKER]), ARTICLES)
    assert rows == [ARTICLES[2], ARTICLES[3], ARTICLES[1], ARTICLES[0]]
    assert meta["dagster/row_count"] == 4
    assert meta["ai/null_inputs"] == 1
    assert meta["ai/operations"] == "rank"


def test_limit_and_score_column(run_component):
    rows, _ = run_component(rank(k=2, score_column="score"), AI(models=[RANKER]), ARTICLES)
    assert rows == [ARTICLES[2] | {"score": 2.0}, ARTICLES[3] | {"score": 1.0}]
    assert "score" not in ARTICLES[2]


def test_language_model_has_no_score(run_component, example_provider):
    asset = RankComponent(**(RankComponent.example | {"score_column": "score"}))
    rows, _ = run_component(asset, AI(), [{"report": "Healthy"}, {"report": "Outage"}])
    assert rows == [{"report": "Outage", "score": None}, {"report": "Healthy", "score": None}]


@pytest.mark.parametrize("rows", [[], [{"title": None}]])
def test_empty_inputs_need_no_requests(run_component, rows):
    result, meta = run_component(rank(), AI(models=[RANKER]), rows)
    assert result == rows
    assert meta["ai/model_calls"] == 0


@pytest.mark.parametrize(
    "bad", [{}, {"title": 42}, {"title": "ok", "score": 1}], ids=["missing", "number", "conflict"]
)
def test_bad_later_row_prevents_inference(run_component, bad):
    with pytest.raises(ConfigurationError, match="row 1"):
        run_component(rank(score_column="score"), AI(), [{"title": "ok"}, bad])


def test_nulls_count_toward_row_limit(run_component):
    with pytest.raises(BudgetExceeded):
        run_component(rank(), AI(max_rows=1), [{"title": None}] * 2)


@pytest.mark.parametrize(
    "options",
    [
        {"query": ""},
        {"instructions": "Newest first"},
        {"k": 0},
        {"input_column": " "},
        {"score_column": "title"},
        {"score_column": " "},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValidationError):
        rank(**options)
