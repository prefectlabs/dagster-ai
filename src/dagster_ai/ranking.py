"""Rank original Python objects using a native ranker, structured generation, or scoring."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import Field, TypeAdapter, ValidationError

from .inputs import input_account
from .plan import Job, Step
from .retrieval import Passage
from .routing import choose
from .specialists import Result, _items
from .types import ConfigurationError, InvalidResponse, Source

T = TypeVar("T")


@dataclass(frozen=True)
class Ranked(Generic[T]):
    """An original item, its zero-based input position, and any provider score."""

    item: T
    index: int
    score: float | None


class _Index(Result):
    index: int = Field(ge=0)


class _Order(Result):
    records: list[_Index]


class _Rank(_Index):
    score: float | None = None


_ranks = TypeAdapter(list[_Rank])
_levels = ("No match", "Weak match", "Partial match", "Strong match", "Excellent match")


def _documents(ai, items, key: Callable | None):
    texts, identities = [], []
    source_accounts = {item.account for item in items if isinstance(item, (Source, Passage))}
    if len(source_accounts) > 1 or (ai.account and source_accounts - {ai.account}):
        raise ConfigurationError("account mismatch")
    account = ai.account
    for item in items:
        account = input_account(item, account)
        value = key(item) if key is not None else item
        if isinstance(value, (Source, Passage)):
            account = input_account(value, account)
            text = value.text
        elif isinstance(value, str):
            text = value
        else:
            raise ConfigurationError(
                "rank expects text, Source, or Passage. Supply key= for other objects."
            )
        original = item if isinstance(item, (Source, Passage)) else value
        if isinstance(original, Passage):
            identity = [
                original.source_id,
                original.version,
                original.start,
                original.end,
                original.account,
            ]
        elif isinstance(original, Source):
            identity = [original.id, original.version, original.account]
        else:
            identity = []
        identities.append(identity)
        texts.append(text)
    return texts, identities


def _joint_job(name, operation, texts, identities, criterion, limit, query):
    def validate(value):
        try:
            if operation == "generate":
                order = _Order.model_validate({"records": value})
                ranks = [_Rank(index=item.index) for item in order.records]
            else:
                ranks = _ranks.validate_python(value, strict=True)
        except ValidationError:
            raise InvalidResponse("invalid ranking response") from None
        if (
            len(ranks) != limit
            or len({r.index for r in ranks}) != limit
            or any(r.index >= len(texts) for r in ranks)
        ):
            raise InvalidResponse("invalid ranking indices")
        return ranks

    schema = None
    if operation == "generate":
        schema = _Order.model_json_schema()
        state = {"candidates": [{"index": i, "text": t} for i, t in enumerate(texts)]}
        if query is not None:
            state["query"] = query
        question = (
            f"Rank the candidates from best to worst. Return exactly {limit} distinct "
            f"input indices in order, using the supplied zero-based indices. {criterion}"
        )
    else:
        state = {"documents": texts, "k": limit}
        question = criterion
    return Job(
        Step(operation, operation, name, tuple(state), question),
        state,
        identities,
        schema,
        validate,
    )


def rank(ai, inputs, instructions, query, key, k, details, model):
    if key is not None and not callable(key):
        raise ConfigurationError("rank key= must be a function that selects text")
    if k is not None and (type(k) is not int or k < 1):
        raise ConfigurationError("k must be a positive integer")
    criterion = query if query is not None else instructions
    if (
        (instructions is not None and query is not None)
        or not isinstance(criterion, str)
        or not criterion.strip()
    ):
        raise ConfigurationError("rank requires either instructions= or query=")
    groups = [_items(ai, group) for group in inputs]
    if not any(groups):
        return [[] for _ in groups]

    name, operation = choose(ai, "rank", model)
    # Keep end-user queries in the data, separate from developer instructions.
    # Native rankers already have a dedicated query field.
    if query is not None and operation != "rank":
        criterion = "Prefer items that best answer the supplied search query."

    # Preflight every group in one stage, including the cost of individual scores.
    jobs = []
    for items in groups:
        if not items:
            continue
        texts, identities = _documents(ai, items, key)
        if operation == "score":
            question = f"How well does the candidate satisfy this criterion? {criterion}"
            context = {"query": query} if query is not None else {}
            step = Step("rank", "score", name, ("text", *context), question, _levels)
            jobs.extend(
                Job(step, {"text": text, **context}, ident)
                for text, ident in zip(texts, identities, strict=True)
            )
        else:
            jobs.append(
                _joint_job(
                    name,
                    operation,
                    texts,
                    identities,
                    criterion,
                    min(k or len(items), len(items)),
                    query,
                )
            )

    results = iter(ai.runtime.run(jobs))
    output = []
    for items in groups:
        if not items:
            output.append([])
            continue
        if operation == "score":
            ranks = [_Rank(index=i, score=next(results)) for i in range(len(items))]
            # Python's stable sort retains input order for equal scores.
            ranks = sorted(ranks, key=lambda r: r.score, reverse=True)[:k]
        else:
            ranks = next(results)
        output.append(
            [Ranked(items[r.index], r.index, r.score) if details else items[r.index] for r in ranks]
        )
    return output
