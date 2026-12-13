import inspect

import dagster_ai
from dagster_ai.components.base import AIAsset

COMPONENTS = [
    obj
    for name in dagster_ai.__all__
    if inspect.isclass(obj := getattr(dagster_ai, name)) and issubclass(obj, AIAsset)
]
