"""Components that pass the upstream value straight to a specialized operation."""

import dagster as dg
import pytest
from pydantic import ValidationError

from dagster_ai import (
    AI,
    ConfigurationError,
    ForecastComponent,
    Image,
    LocateComponent,
    ParseComponent,
    SegmentComponent,
    Source,
    TrackComponent,
)
from dagster_ai.models.local import SeasonalNaive

pytestmark = pytest.mark.usefixtures("test_bindings")

PDF = b"%PDF-1.7 invoice"
PHOTO = Image(b"encoded photo")


class LocalAI(AI):
    def adapters(self):
        return {"weekly": SeasonalNaive("v1", period=2)}


def client():
    return LocalAI(models=["fixture:specialists-v1", "weekly"])


CASES = [
    (ForecastComponent, {"horizon": 3}, [4, 8, 5, 9]),
    (LocateComponent, {"description": "Net 30"}, "Old: Net 30. New: Net 30."),
    (LocateComponent, {"description": "parcel"}, PHOTO),
    (ParseComponent, {}, PDF),
    (SegmentComponent, {"description": "parcel"}, PHOTO),
    (TrackComponent, {"description": "parcel"}, [PHOTO, PHOTO]),
]
cases = pytest.mark.parametrize(
    ("component", "settings", "value"),
    CASES,
    ids=["forecast", "locate-text", "locate-image", "parse", "segment", "track"],
)


def build(component, **settings):
    return component(asset_key="result", upstream_asset_key="source", **settings)


@cases
def test_single_input_matches_python(run_component, component, settings, value):
    name = component.operation().lower()
    result, meta = run_component(build(component, **settings), client(), value)
    assert result == getattr(client(), name)(value, **settings)
    assert meta["ai/operations"] == name


@cases
def test_map_keeps_the_shape_of_the_collection(run_component, component, settings, value):
    expected = getattr(client(), component.operation().lower())(value, **settings)
    asset = build(component, map=True, **settings)
    rows, meta = run_component(asset, client(), [value, value])
    assert rows == [expected, expected]
    # Store plain values, without a second copy of every input.
    assert type(rows) is list
    assert meta["ai/inputs"] == 2
    keyed, _ = run_component(asset, client(), {"a": value})
    assert keyed == {"a": expected}


def test_locate_combines_sources_unless_mapped(run_component):
    sources = [Source.local(text) for text in ("Net 30", "Net 30 again")]
    settings = {"description": "Net 30"}
    combined, _ = run_component(build(LocateComponent, **settings), client(), sources)
    assert [c.quote for c in combined] == ["Net 30", "Net 30"]
    separate, _ = run_component(build(LocateComponent, map=True, **settings), client(), sources)
    assert [len(group) for group in separate] == [1, 1]


def test_model_override_reaches_the_operation(run_component):
    with pytest.raises(ConfigurationError):
        run_component(build(ParseComponent, model_id="weekly"), client(), PDF)


def test_asset_identity():
    asset = build(ParseComponent).build_defs(dg.ComponentTree.for_test().load_context)
    [definition] = asset.assets
    assert definition.dependency_keys == {dg.AssetKey("source")}
    assert definition.get_asset_spec().kinds == {"AI", "parse"}


@pytest.mark.parametrize(
    ("component", "settings"),
    [
        (ForecastComponent, {"horizon": 0}),
        (LocateComponent, {"description": " "}),
        (SegmentComponent, {"description": ""}),
        (TrackComponent, {"description": ""}),
        (ParseComponent, {"asset_key": "source"}),
    ],
)
def test_invalid_settings(component, settings):
    with pytest.raises(ValidationError):
        component(**({"asset_key": "result", "upstream_asset_key": "source"} | settings))
