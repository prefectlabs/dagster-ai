from typing import Annotated

import dagster as dg
from pydantic import field_validator

from .base import ComponentScaffolder, ValueAsset, control


@dg.scaffold_with(ComponentScaffolder)
class ForecastComponent(ValueAsset):
    """Predict the next values in a series."""

    example = dict(
        asset_key="order_forecast",
        upstream_asset_key="daily_orders",
        horizon=7,
    )
    horizon: Annotated[int, control("Number of periods to predict")]

    @field_validator("horizon")
    @classmethod
    def positive_horizon(cls, value):
        if value < 1:
            raise ValueError("Predict at least one period")
        return value

    def settings(self):
        return {"horizon": self.horizon}
