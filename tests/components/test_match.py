import dagster as dg
import pytest
from pydantic import ValidationError

from dagster_ai import AI, BudgetExceeded, ConfigurationError, MatchComponent, Unresolved

pytestmark = pytest.mark.usefixtures("example_provider")

CHARGES = [{"memo": t} for t in ["AWS EMEA", None, "JOES PIZZA NYC"]]
VENDORS = [
    {"id": 1, "name": "Amazon"},
    {"id": 2, "name": None},
    {"id": 3, "name": "Amazon Web Services"},
    {"id": 4, "name": "Delta Air Lines"},
]


def build(**options):
    return MatchComponent(**(MatchComponent.example | options))


def run(component, charges=CHARGES, vendors=VENDORS, ai=None):
    @dg.asset(name="charges")
    def left():
        return charges

    @dg.asset(name="vendors")
    def right():
        return vendors

    ctx = dg.ComponentTree.for_test().load_context
    assets = component.build_defs(ctx).assets
    result = dg.materialize_to_memory([left, right, *assets], resources={"ai": ai or AI()})
    event = result.asset_materializations_for_node("matched_charges")[0]
    return result.output_for_node("matched_charges"), {
        k: v.value for k, v in event.metadata.items()
    }


def test_adds_the_id_of_the_matching_row():
    rows, meta = run(build(confidence_column="confidence"))
    assert rows == [
        {"memo": "AWS EMEA", "vendor_id": 3, "confidence": 0.95},
        {"memo": None, "vendor_id": None, "confidence": None},
        {"memo": "JOES PIZZA NYC", "vendor_id": None, "confidence": 0.95},
    ]
    assert meta["ai/null_inputs"] == 1
    assert meta["ai/model_calls"] == 2


def test_writes_the_text_without_an_id_column():
    rows, _ = run(build(candidates_id_column="", group_size=2))
    assert [r["vendor_id"] for r in rows] == ["Amazon Web Services", None, None]


def test_uncertain_match_needs_a_nullable_column():
    charges = [{"memo": "DELTA"}]
    with pytest.raises(Unresolved):
        run(build(min_confidence=0.8), charges)
    rows, _ = run(build(min_confidence=0.8, nullable=True, confidence_column="confidence"), charges)
    assert rows == [{"memo": "DELTA", "vendor_id": None, "confidence": 0.6}]


def test_rows_that_repeat_an_id_are_interchangeable():
    repeated = {"id": 3, "name": "Amazon Web Services", "city": "Dublin"}
    rows, _ = run(build(), CHARGES[:1], [*VENDORS, repeated])
    assert rows[0]["vendor_id"] == 3
    with pytest.raises(Unresolved):
        run(build(), CHARGES[:1], [*VENDORS, repeated | {"id": 9}])


@pytest.mark.parametrize("bad", [{"id": 5}, {"id": 5, "name": 7}, {"name": "Acme"}])
def test_bad_candidate_prevents_inference(bad):
    with pytest.raises(ConfigurationError, match="row 4"):
        run(build(), vendors=[*VENDORS, bad])


def test_candidates_count_toward_the_row_limit():
    with pytest.raises(BudgetExceeded):
        run(build(), ai=AI(max_rows=3))


@pytest.mark.parametrize(
    "options",
    [
        {"candidates_asset_key": "charges"},
        {"candidates_asset_key": "matched_charges"},
        {"candidates_column": " "},
        {"candidates_id_column": " "},
        {"group_size": 1},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValidationError):
        build(**options)
