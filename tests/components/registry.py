import inspect

import dagster_ai
from dagster_ai.components.base import AIAsset

COMPONENTS = [
    obj
    for name in dagster_ai.__all__
    if inspect.isclass(obj := getattr(dagster_ai, name)) and issubclass(obj, AIAsset)
]

# Operations outside the default models. Their guides show a complete Component.
SPECIALIZED = {
    dagster_ai.EstimateComponent,
    dagster_ai.ForecastComponent,
    dagster_ai.LocateComponent,
    dagster_ai.ParseComponent,
    dagster_ai.SegmentComponent,
    dagster_ai.TrackComponent,
}
DEMO = [c for c in COMPONENTS if c not in SPECIALIZED]
