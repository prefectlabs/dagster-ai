"""Only built-in values and project-approved records may be selected in forms."""

from typing import Annotated

from pydantic import BaseModel

from ..types import ConfigurationError
from .base import ColumnAsset, control, registered

SCALARS = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list[str]": list[str],
    "list[int]": list[int],
    "list[float]": list[float],
}


def record_type(context, name):
    target = registered(context, "SCHEMAS", name, type)
    if not issubclass(target, BaseModel):
        raise ConfigurationError("SCHEMAS must map names to Pydantic models")
    return target


def result_type(context, name):
    if name in SCALARS:
        return SCALARS[name]
    return record_type(context, name)


def column_value(value):
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value


class TypedColumn(ColumnAsset):
    result_type: Annotated[str, control("Result type or schema name")] = "str"
    model_id: Annotated[str, control("Language model override", advanced=True)] = ""
    decision_model: Annotated[str, control("Decision model override", advanced=True)] = ""

    def parameters(self, context):
        if self.result_type == "bool" and self.model_id:
            raise ConfigurationError("For bool set only a decision model")
        return {"target": result_type(context, self.result_type)}

    def models(self):
        return dict(model=self.model_id or None, decision_model=self.decision_model or None)
