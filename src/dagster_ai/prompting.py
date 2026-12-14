"""Prepare data for one prompt without interpolating it into instructions."""

import json
from typing import TYPE_CHECKING

from pydantic_core import PydanticSerializationError, to_jsonable_python

from .decisions import DecisionInput
from .types import ConfigurationError, InvalidResponse, Source

if TYPE_CHECKING:
    from .client import AI


def prompt_source(ai: "AI", context: object) -> Source:
    """Keep instructions separate from data, including structured context."""
    if isinstance(context, DecisionInput):
        raise ConfigurationError("pass only the evidence as prompt context")
    if isinstance(context, (Source, str)):
        return ai._sources(context)[0]
    if context is None:
        return ai._sources("")[0]

    try:
        data = to_jsonable_python(context)
        text = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (PydanticSerializationError, ValueError, TypeError, RecursionError):
        raise ConfigurationError("prompt context must be JSON serializable") from None

    # Validate structured inputs before flattening them for text and decision adapters.
    accounts = {ai.account} if ai.account else set()

    def check_scope(value):
        if isinstance(value, dict):
            if isinstance(value.get("account"), str) and value["account"]:
                accounts.add(value["account"])
            for child in value.values():
                check_scope(child)
        elif isinstance(value, list):
            for child in value:
                check_scope(child)

    check_scope(data)
    if len(accounts) > 1:
        raise ConfigurationError("account mismatch")
    if ai.require_redaction:
        ai.runtime.guard.check(data)
    return ai._sources(text)[0]


def text_result(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidResponse("expected a text response")
    return value
