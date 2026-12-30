import math

import pytest
from pydantic import ValidationError

from dagster_ai import AI, EstimateComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def estimate(**options):
    return EstimateComponent(**(EstimateComponent.example | options))


def test_median_and_interval_become_columns(run_component):
    rows, meta = run_component(
        estimate(), AI(models=["fixture:specialists-v1"]), [{"terms": "Net 30."}, {"terms": None}]
    )
    assert rows == [
        {"terms": "Net 30.", "median": 30.0, "p10": 21.0, "p90": 38.0},
        {"terms": None, "median": None, "p10": None, "p90": None},
    ]
    assert meta["ai/operations"] == "estimate"


def test_interval_columns_are_optional(run_component):
    rows, _ = run_component(
        estimate(output_column="days", low_column="", high_column="latest"),
        AI(models=["fixture:specialists-v1"]),
        [{"terms": "Net 30."}],
    )
    assert rows == [{"terms": "Net 30.", "days": 30.0, "latest": 38.0}]


@pytest.mark.parametrize(
    "options",
    [
        {"bounds": [0]},
        {"bounds": [120, 0]},
        {"bounds": [0, math.inf]},
        {"question": " "},
        {"low_column": "median"},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValidationError):
        estimate(**options)
