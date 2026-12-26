"""Prepare data for one prompt without interpolating it into instructions."""

import json
from typing import TYPE_CHECKING

from pydantic_core import PydanticSerializationError, to_jsonable_python

from .inputs import input_account
from .types import ConfigurationError, InvalidResponse, Source, digest

if TYPE_CHECKING:
    from .client import AI


def prompt_source(ai: "AI", context: object) -> Source:
    """Keep instructions separate from data, including structured context."""
    if isinstance(context, (Source, str)):
        return ai._sources(context)[0]
    if context is None:
        return ai._sources("")[0]

    account = input_account(context, ai.account)
    try:
        data = to_jsonable_python(context)
        account = input_account(data, account)
        text = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (PydanticSerializationError, ValueError, TypeError, RecursionError):
        raise ConfigurationError("prompt input must be JSON serializable") from None

    if ai.require_redaction:
        ai.runtime.guard.check(data)
    return Source.local(text).model_copy(update={"account": account})


def with_context(item: Source, context: Source) -> Source:
    """Pair one item with the shared context as a single piece of evidence."""
    if item.account and context.account and item.account != context.account:
        raise ConfigurationError("account mismatch")
    text = json.dumps({"context": context.text, "data": item.text}, ensure_ascii=False)
    return Source(
        id=digest([item.id, context.id]),
        version=digest([item.version, context.version]),
        account=item.account or context.account,
        text=text,
    )


def text_result(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidResponse("expected a text response")
    return value
