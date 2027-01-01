"""Deterministic local search and context assembly for small collections."""

import json
import math
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from .types import ConfigurationError, Source, Vector, digest


class Passage(BaseModel):
    """Only the selected span, without a copy of the surrounding document."""

    model_config = ConfigDict(frozen=True)
    source_id: str
    version: str
    start: int
    end: int
    text: str
    score: float
    account: str


def retrieve(
    query: Vector,
    vectors: Iterable[Vector],
    sources: Iterable[Source],
    *,
    k: int = 5,
    min_score: float = 0.0,
) -> list[Passage]:
    """Rank authorized, version-matched spans by cosine similarity."""
    if query.input_type != "query" or k < 1 or not -1 <= min_score <= 1:
        raise ConfigurationError("expected a query, positive k, and cosine cutoff in [-1, 1]")
    lookup: dict[str, tuple[Source, str]] = {}
    for source in sources:
        if source.id in lookup or source.account != query.account:
            raise ConfigurationError("duplicate source or account mismatch")
        lookup[source.id] = (source, digest(source.text))
    hits = []
    seen = set()
    qnorm = math.hypot(*query.values)
    for doc in vectors:
        if (
            doc.input_type != "document"
            or doc.account != query.account
            or doc.source_id not in lookup
        ):
            raise ConfigurationError("expected a document from the authorized sources")
        source, fingerprint = lookup[doc.source_id]
        if (
            doc.version != source.version
            or doc.fingerprint != fingerprint
            or not 0 <= doc.start < doc.end <= len(source.text)
        ):
            raise ConfigurationError("stale document or invalid span")
        dot = query.similarity(doc)
        norm = qnorm * math.hypot(*doc.values)
        if not norm:
            continue
        score = dot / norm
        if not math.isfinite(score):
            raise ConfigurationError("invalid similarity")
        score = max(-1.0, min(1.0, score))
        identity = (doc.source_id, doc.start, doc.end)
        if score <= min_score or identity in seen:
            continue
        seen.add(identity)
        hits.append(
            Passage(
                source_id=doc.source_id,
                version=doc.version,
                start=doc.start,
                end=doc.end,
                text=source.text[doc.start : doc.end],
                score=score,
                account=doc.account,
            )
        )
    return sorted(hits, key=lambda hit: -hit.score)[:k]


def pack(passages: Iterable[Passage], *, max_bytes: int) -> str:
    """Build a UTF-8 bounded JSON array of complete passages with source coordinates."""
    if max_bytes < 2:
        raise ConfigurationError("at least two bytes required")
    remaining = max_bytes - 2
    items: list[str] = []
    seen = set()
    account = None
    for hit in passages:
        if account is not None and account != hit.account:
            raise ConfigurationError("account mismatch")
        account = hit.account
        identity = (hit.source_id, hit.version, hit.start, hit.end)
        if identity in seen:
            continue
        seen.add(identity)
        item = json.dumps(
            hit.model_dump(exclude={"account", "score"}), ensure_ascii=False, separators=(",", ":")
        )
        size = len(item.encode()) + int(bool(items))
        if size <= remaining:
            items.append(item)
            remaining -= size
    return "[" + ",".join(items) + "]"
