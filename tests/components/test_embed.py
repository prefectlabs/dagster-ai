from types import SimpleNamespace

import dagster as dg
import pytest
from pydantic import ValidationError

from dagster_ai import AI, BudgetExceeded, ConfigurationError, EmbedComponent

pytestmark = pytest.mark.usefixtures("test_bindings", "example_provider")


def embed(**options):
    return EmbedComponent(**(EmbedComponent.example | {"space_column": ""} | options))


def test_asset_identity_and_defaults():
    comp = embed(asset_key="out/indexed", upstream_asset_key="in/tickets")
    assets = list(comp.build_defs(dg.ComponentTree.for_test().load_context).assets)
    assert len(assets) == 1
    assert assets[0].key == dg.AssetKey(["out", "indexed"])
    assert assets[0].dependency_keys == {dg.AssetKey(["in", "tickets"])}
    assert assets[0].get_asset_spec().kinds == {"AI", "embed"}


def test_row_alignment_and_usage(run_component):
    ai = AI(embedding_model="fixture:tickets-v1")
    rows = [
        {"id": 1, "question": "billing"},
        {"id": 2, "question": None},
        {"id": 3, "question": "security"},
    ]
    result, meta = run_component(embed(resource_key="vectors", space_column="space"), ai, rows)
    first, last = ai.embed.map(["billing", "security"]).outputs()
    assert result == [
        rows[0] | {"embedding": first.values, "space": first.space},
        rows[1] | {"embedding": None, "space": None},
        rows[2] | {"embedding": last.values, "space": last.space},
    ]
    assert "embedding" not in rows[0]
    assert meta["ai/embedding_calls"] == 2
    assert meta["ai/dimensions"] == 4
    assert meta["ai/vector_space"] == first.space
    assert meta["ai/null_inputs"] == 1
    assert meta["dagster/row_count"] == 3
    assert "billing" not in str(meta)


@pytest.mark.parametrize("rows", [[], [{"question": None}]])
def test_empty_inputs_need_no_requests(run_component, rows):
    result, meta = run_component(embed(), AI(embedding_model="fixture:tickets-v1"), rows)
    assert result == [row | {"embedding": None} for row in rows]
    assert meta["ai/model_calls"] == 0


@pytest.mark.parametrize("bad", [{}, {"question": 42}, {"question": "ok", "embedding": []}])
def test_bad_later_row_prevents_inference(run_component, bad):
    with pytest.raises(ConfigurationError, match="row 1"):
        run_component(embed(), AI(), [{"question": "ok"}, bad])


@pytest.mark.parametrize(
    "options",
    [
        {"space_column": "embedding"},
        {"input_column": " "},
        {"asset_key": "tickets"},
        {"upstream_asset_key": "bad//key"},
        {"resource_key": "_private"},
        {"allow_external": True},
    ],
)
def test_invalid_bindings(options):
    with pytest.raises(ValidationError):
        embed(**options)


def test_model_must_be_allowed(run_component):
    with pytest.raises(ConfigurationError, match="not in allowed_models"):
        run_component(
            embed(model_id="fixture:hash-v1"),
            AI(allowed_models=["fixture:tickets-v1"]),
            [{"question": "x"}],
        )


def test_nulls_still_count_toward_row_limit(run_component):
    with pytest.raises(BudgetExceeded):
        run_component(embed(), AI(max_rows=1), [{"question": None}] * 2)


def test_partition_scopes_cache_and_rejects_cross_account(run_component, monkeypatch):
    registry = SimpleNamespace(PARTITIONS={"customers": dg.StaticPartitionsDefinition(["a", "b"])})
    monkeypatch.setattr("dagster_ai.components.base.import_module", lambda module: registry)
    ai = AI(embedding_model="fixture:tickets-v1")
    asset = embed(partitions="customers")
    rows = [{"question": "security"}]
    _, a = run_component(asset, ai, rows, partition="a")
    _, b = run_component(asset, ai, rows, partition="b")
    assert a["ai/vector_space"] != b["ai/vector_space"]
    with pytest.raises(ConfigurationError, match="account mismatch"):
        run_component(asset, ai.for_partition("a"), rows, partition="b")


def test_decision_and_language_models_cannot_supply_an_embedding(run_component):
    with pytest.raises(ConfigurationError):
        run_component(
            embed(),
            AI(llm="fixture:text-v1", decision_model="fixture:decisions-v1"),
            [{"question": "billing"}],
        )


def test_search_matches_component_override_and_validates_space(
    run_component, monkeypatch, tmp_path
):
    monkeypatch.setenv("DAGSTER_HOME", str(tmp_path))
    from customer_intelligence import catalog

    ai = catalog.client()
    assert ai.embed("billing").model == "openai:text-embedding-3-large"
    model = "fixture:hash-v1"
    rows, meta = run_component(
        embed(model_id=model, space_column="space"), ai, [{"id": 1, "question": "billing"}]
    )
    assert meta["ai/dimensions"] == 256
    assert meta["ai/embedding_calls"] == 1
    assert meta["ai/generation_calls"] == 0
    topics = [{"id": 1, "question": "billing", "topics": ["billing"]}]
    catalog.search_index(rows, topics)
    assert catalog.search("billing", model=model) == ("billing",)
    with pytest.raises(ValueError, match="query model"):
        catalog.search("billing")

    for change in [{"space": "different-revision"}, {"embedding": [1.0]}]:
        catalog.search_index([rows[0] | change], topics)
        with pytest.raises(ValueError, match="query model"):
            catalog.search("billing", model=model)


def test_index_rejects_stale_branches_and_handles_empty_data(monkeypatch, tmp_path):
    monkeypatch.setenv("DAGSTER_HOME", str(tmp_path))
    from customer_intelligence import catalog

    row = {"id": 1, "question": "billing", "space": "a", "embedding": [1.0]}
    topics = [{"id": 1, "question": "pricing", "topics": ["pricing"]}]
    with pytest.raises(ValueError, match="same tickets"):
        catalog.search_index([row], topics)
    with pytest.raises(ValueError, match="single model"):
        catalog.search_index(
            [row, row | dict(id=2, space="b")], [row | dict(topics=[]), row | dict(id=2, topics=[])]
        )
    assert catalog.search_index([], []) == 0
    assert catalog.search("billing") is None
