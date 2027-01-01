"""The public boundary for storing predictions outside the client."""

import json
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from .types import CacheError, Reply


@runtime_checkable
class PredictionCache(Protocol):
    """Storage for model responses, shared by any number of clients.

    Dagster AI builds the keys, validates the entries, and decides when to send a
    request. An implementation stores text and is free to expire or evict any entry.

    Both methods receive a scope, which identifies the client's tenant, account, and
    authority. Keys already differ between scopes, so an implementation can use the scope
    to partition or delete its data. Calls can arrive from several threads at once.
    """

    def get_many(self, scope: str, keys: Sequence[str]) -> Mapping[str, str | bytes | None]:
        """Return the stored entries. Omit a missing key or map it to None.

        One call covers every distinct request in a stage. Raising stops the operation
        before it sends any of them.
        """
        ...

    def set_many(self, scope: str, entries: Mapping[str, str]) -> None:
        """Store validated entries, replacing any with the same keys.

        Raising stops the operation from sending more requests.
        """
        ...


def check_cache(cache) -> bool:
    """Accept an instance with both methods. A class has them too, but can't be called."""
    return isinstance(cache, PredictionCache) and not isinstance(cache, type)


def read(cache: PredictionCache, scope: str, keys: Sequence[str]) -> dict[str, Reply]:
    """Look up every key at once. Only an absent entry counts as a miss."""
    if not keys:
        return {}
    try:
        found = cache.get_many(scope, keys)
        if not isinstance(found, Mapping):
            raise TypeError("get_many must return a mapping")
        entries = {key: found.get(key) for key in keys}
    except Exception as error:
        raise CacheError("prediction cache lookup failed before sending requests") from error
    replies = {}
    for key, entry in entries.items():
        if entry is None:
            continue
        try:
            reply = Reply.model_validate(json.loads(entry))
        except (TypeError, ValueError):
            # The parser's message can quote the stored response.
            raise CacheError(f"prediction cache entry {key[:12]} is unreadable") from None
        if reply.key != key:
            raise CacheError(f"prediction cache returned another entry for {key[:12]}")
        replies[key] = reply
    return replies


class CacheWriter:
    """Group the responses from one stage into bulk writes.

    A write happens when a response arrives at least `interval` seconds after the previous
    write, and once more when the stage ends. An interval of zero writes each response
    immediately.
    """

    def __init__(self, cache: PredictionCache, scope: str, interval: float):
        self.cache = cache
        self.scope = scope
        self.interval = interval
        self.lock = threading.Lock()
        self.pending: dict[str, str] = {}
        self.written = time.monotonic()
        self.failed = False

    def check(self) -> None:
        """Stop sending requests whose answers could not be stored."""
        if self.failed:
            raise CacheError("prediction cache write failed earlier in this stage")

    def add(self, key: str, reply: Reply) -> None:
        entry = json.dumps(reply.model_dump(mode="json"), allow_nan=False)
        with self.lock:
            self.pending[key] = entry
            if time.monotonic() - self.written < self.interval:
                return
        self.flush()

    def flush(self) -> None:
        with self.lock:
            entries, self.pending = self.pending, {}
            self.written = time.monotonic()
        if not entries:
            return
        self.check()
        try:
            self.cache.set_many(self.scope, entries)
        except Exception as error:
            self.failed = True
            raise CacheError("prediction cache write failed") from error
