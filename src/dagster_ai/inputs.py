"""Check local metadata before serializers can discard it or turn it into evidence."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass

from pydantic import BaseModel

from .results import MappedResult
from .types import ConfigurationError


@dataclass(frozen=True, kw_only=True)
class DecisionInput:
    """One question about an opaque row identity, with its projected evidence."""

    identity: str
    field: str
    revision: str
    question: str
    evidence: Mapping[str, object]


def input_account(value: object, account: str) -> str:
    """Resolve one account per request, including fields excluded from serialization."""

    def visit(item):
        nonlocal account
        if isinstance(item, MappedResult):
            raise ConfigurationError("use .output when embedding a mapped result inside a record")
        if isinstance(item, DecisionInput):
            raise ConfigurationError(
                "pass only the evidence as data or supply each DecisionInput with .map()"
            )
        if isinstance(item, BaseModel):
            item = {**vars(item), **(item.model_extra or {})}
        elif is_dataclass(item) and not isinstance(item, type):
            item = {f.name: getattr(item, f.name) for f in fields(item)}

        if isinstance(item, Mapping):
            owner = item.get("account")
            if owner:
                if not isinstance(owner, str) or (account and owner != account):
                    raise ConfigurationError("account mismatch")
                account = owner
            for child in item.values():
                visit(child)
        elif isinstance(item, (Sequence, set, frozenset)) and not isinstance(
            item, (str, bytes, bytearray, memoryview)
        ):
            for child in item:
                visit(child)
        elif isinstance(item, Iterator):
            raise ConfigurationError("materialize nested iterators before supplying evidence")

    try:
        visit(value)
    except RecursionError:
        raise ConfigurationError("expected acyclic input") from None
    return account
