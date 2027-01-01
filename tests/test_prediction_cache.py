"""A custom prediction cache stores entries. The client keeps every other responsibility."""

import json
import sqlite3
import threading
from typing import Literal

import dagster as dg
import pytest
from pydantic import BaseModel, PrivateAttr

from dagster_ai import (
    AI,
    CacheError,
    ConfigurationError,
    DecisionAdapter,
    ExecutionError,
    Generator,
    PredictionCache,
    Reply,
    TransientError,
    Unresolved,
    runtime,
)

CHOICES = ["billing", "security"]


class Memory:
    """A bulk cache that records its traffic. It is falsy until something is stored."""

    def __init__(self):
        self.entries = {}
        self.reads = []
        self.writes = []
        self.scopes = set()

    def __len__(self):
        return len(self.entries)

    def get_many(self, scope, keys):
        self.scopes.add(scope)
        self.reads.append(list(keys))
        return {key: self.entries[key] for key in keys if key in self.entries}

    def set_many(self, scope, entries):
        self.scopes.add(scope)
        self.writes.append(dict(entries))
        self.entries.update(entries)


class Unreadable(Memory):
    def get_many(self, scope, keys):
        raise ConnectionError("cache is down")


class Unwritable(Memory):
    def set_many(self, scope, entries):
        raise ConnectionError("cache is down")


class Model(DecisionAdapter):
    def invoke(self, request):
        with LOCK:
            SENT.append(request)
        text = str(request.state)
        if "outage" in text:
            raise TransientError("provider is down")
        if "abstain" in text:
            return Reply(key=request.key, value=None, tokens=0)
        if request.operation == "decide":
            return Reply(key=request.key, value=0.95, tokens=0)
        value = next((c for c in request.options if c in text), request.options[0])
        return Reply(key=request.key, value=value, confidence=0.8, tokens=0)


class Writer(Generator):
    def invoke(self, request):
        with LOCK:
            SENT.append(request)
        return Reply(key=request.key, value=[{"title": "Invoice"}], tokens=0)


SENT = []
LOCK = threading.Lock()


class Client(AI):
    revision: str = "1"

    def adapters(self):
        return {
            "model": Model(self.revision, 0.0),
            "backup": Model("backup", 0.0),
            "writer": Writer("1", 0.0),
        }


@pytest.fixture(autouse=True)
def sent():
    SENT.clear()
    return SENT


@pytest.fixture
def cache():
    return Memory()


def client(cache, **settings):
    return Client(cache=cache, **{"decision_model": "model", "llm": "writer", **settings})


# Reuse


def test_independent_clients_share_predictions(cache, sent):
    assert client(cache).classify("security", CHOICES) == "security"
    warm = client(cache)
    assert warm.classify("security", CHOICES) == "security"
    assert warm.stats.calls == 0 and warm.stats.hits == 1
    assert len(sent) == 1


def test_cache_hits_work_after_the_request_limit(cache):
    client(cache).classify("security", CHOICES)
    assert client(cache, max_requests=0).classify("security", CHOICES) == "security"


def test_tighter_cutoff_reuses_the_prediction(cache, sent):
    client(cache).classify("security", CHOICES)
    strict = client(cache, min_confidence=0.9)
    with pytest.raises(Unresolved):
        strict.classify("security", CHOICES)
    assert len(sent) == 1


def test_tighter_threshold_reuses_the_prediction(cache, sent):
    assert client(cache).decide("a promise", "Is this a promise?") is True
    strict = client(cache, threshold=0.99)
    assert strict.decide("a promise", "Is this a promise?", nullable=True) is None
    assert len(sent) == 1


def test_every_stage_of_a_record_is_reused(cache, sent):
    class Ticket(BaseModel):
        title: str
        team: Literal["billing", "security"]

    args = ("An invoice", Ticket)
    first = client(cache).cast(*args, instructions="Pick a title and a team")
    requests = len(sent)
    assert client(cache).cast(*args, instructions="Pick a title and a team") == first
    assert requests == len(sent) == 2


def test_samples_bypass_the_cache(cache):
    class Ticket(BaseModel):
        title: str

    client(cache).sample(Ticket, n=1)
    assert cache.reads == cache.writes == []


# Invalidation


@pytest.mark.parametrize(
    "change",
    [
        {"data": "billing"},
        {"choices": ["security", "billing"]},
        {"instructions": "Prefer billing"},
        {"settings": {"revision": "2"}},
        {"settings": {"prompt_version": "2"}},
        {"settings": {"cache_epoch": "2"}},
        {"settings": {"output_tokens": 100}},
    ],
    ids=["input", "choices", "instructions", "revision", "prompt", "epoch", "output_tokens"],
)
def test_relevant_changes_need_a_new_prediction(cache, sent, change):
    client(cache).classify("security", CHOICES)
    client(cache, **change.get("settings", {})).classify(
        change.get("data", "security"),
        change.get("choices", CHOICES),
        instructions=change.get("instructions", ""),
    )
    assert len(sent) == 2


def test_changed_schema_needs_a_new_prediction(cache, sent):
    class First(BaseModel):
        title: str

    class Second(BaseModel):
        title: str | None

    for schema in (First, Second):
        client(cache).cast("An invoice", schema)
    assert len(sent) == 2


def test_evicted_entry_is_a_miss(cache, sent):
    client(cache).classify("security", CHOICES)
    cache.entries.clear()
    assert client(cache).classify("security", CHOICES) == "security"
    assert len(sent) == 2


# Isolation


@pytest.mark.parametrize("scope", ["tenant", "account", "authority"])
def test_scopes_never_share_predictions(cache, sent, scope):
    client(cache).classify("security", CHOICES)
    client(cache, **{scope: "other"}).classify("security", CHOICES)
    assert len(sent) == 2
    assert len(cache.scopes) == 2


def test_cache_receives_the_public_scope(cache):
    ai = client(cache, tenant="acme")
    ai.classify("security", CHOICES)
    assert cache.scopes == {ai.cache_scope}


def test_entry_for_another_request_is_rejected(cache, sent):
    client(cache).classify("security", CHOICES)
    (entry,) = cache.entries.values()
    cache.get_many = lambda scope, keys: dict.fromkeys(keys, entry)
    with pytest.raises(CacheError, match="returned another entry"):
        client(cache, tenant="other").classify("security", CHOICES)
    assert len(sent) == 1


# Bulk access


def test_map_reads_and_writes_in_bulk(cache):
    client(cache).classify.map([f"billing {i}" for i in range(20)], CHOICES)
    assert [len(keys) for keys in cache.reads] == [20]
    assert [len(entries) for entries in cache.writes] == [20]


def test_map_sends_only_the_misses(cache):
    client(cache).classify.map(["billing 1", "billing 2"], CHOICES)
    ai = client(cache)
    ai.classify.map(["billing 1", "billing 2", "billing 3"], CHOICES)
    assert ai.stats.calls == 1 and ai.stats.hits == 2


def test_map_preserves_order_and_repeats(cache):
    client(cache).classify("security", CHOICES)
    rows = ["billing", "security", "billing", "security"]
    assert client(cache).classify.map(rows, CHOICES).outputs() == rows


def test_repeated_inputs_are_looked_up_once(cache):
    client(cache).classify.map(["billing"] * 5, CHOICES)
    assert [len(keys) for keys in cache.reads] == [1]


def test_fallback_keys_share_the_lookup(cache):
    client(cache).decide("a promise", "Is this a promise?", fallback="backup")
    assert [len(keys) for keys in cache.reads] == [2]


def test_long_stage_writes_before_it_ends(cache, monkeypatch):
    monkeypatch.setattr(runtime, "WRITE_INTERVAL", 0)
    client(cache, concurrency=1).classify.map(["billing 1", "billing 2"], CHOICES)
    assert [len(entries) for entries in cache.writes] == [1, 1]


def test_failed_map_keeps_finished_predictions(cache):
    with pytest.raises(TransientError):
        client(cache, concurrency=1).classify.map(["billing", "outage"], CHOICES)
    assert client(cache, max_requests=0).classify("billing", CHOICES) == "billing"


# Storage formats


@pytest.mark.parametrize("encode", [str, str.encode], ids=["text", "bytes"])
def test_entries_can_return_as_text_or_bytes(cache, encode):
    client(cache).classify("security", CHOICES)
    cache.entries = {key: encode(entry) for key, entry in cache.entries.items()}
    assert client(cache, max_requests=0).classify("security", CHOICES) == "security"


def test_none_is_a_miss(cache, sent):
    cache.get_many = lambda scope, keys: dict.fromkeys(keys)
    assert client(cache).classify("security", CHOICES) == "security"
    assert len(sent) == 1


# Failures


def test_failed_lookup_sends_nothing(sent):
    with pytest.raises(CacheError, match="lookup failed") as error:
        client(Unreadable()).classify("security", CHOICES)
    assert isinstance(error.value.__cause__, ConnectionError)
    assert sent == []


def test_failed_lookup_ignores_fallback_and_error_recording(sent):
    with pytest.raises(CacheError):
        client(Unreadable(), retries=2).decide(
            "a promise", "Is this a promise?", fallback="backup", details=True, on_error="record"
        )
    assert sent == []


@pytest.mark.parametrize("result", [None, [], "text"])
def test_lookup_requires_a_mapping(cache, sent, result):
    cache.get_many = lambda scope, keys: result
    with pytest.raises(CacheError, match="lookup failed"):
        client(cache).classify("security", CHOICES)
    assert sent == []


@pytest.mark.parametrize("entry", ["", "not json", "{}", "[]", 3])
def test_unreadable_entry_sends_nothing(cache, sent, entry):
    cache.get_many = lambda scope, keys: dict.fromkeys(keys, entry)
    with pytest.raises(CacheError, match="unreadable"):
        client(cache).classify("security", CHOICES)
    assert sent == []


def test_unreadable_entry_stays_out_of_the_error(cache):
    cache.get_many = lambda scope, keys: dict.fromkeys(keys, json.dumps({"secret": "hunter2"}))
    with pytest.raises(CacheError) as error:
        client(cache).classify("security", CHOICES)
    assert "hunter2" not in str(error.value)
    assert error.value.__suppress_context__


def test_failed_write_raises():
    with pytest.raises(CacheError, match="write failed") as error:
        client(Unwritable()).classify("security", CHOICES)
    assert isinstance(error.value.__cause__, ConnectionError)


def test_failed_write_stops_later_requests(sent, monkeypatch):
    monkeypatch.setattr(runtime, "WRITE_INTERVAL", 0)
    with pytest.raises(CacheError, match="write failed"):
        client(Unwritable(), concurrency=1).classify.map(["billing 1", "billing 2"], CHOICES)
    assert len(sent) == 1


def test_provider_failure_mentions_a_failed_write():
    with pytest.raises(TransientError) as error:
        client(Unwritable(), concurrency=1).classify.map(["billing", "outage"], CHOICES)
    assert "write failed" in error.value.__notes__[0]


def test_cache_errors_are_separate_from_provider_errors():
    assert not issubclass(CacheError, ExecutionError)


# Configuration


def test_protocol_recognizes_an_implementation(cache):
    assert isinstance(cache, PredictionCache)


@pytest.mark.parametrize("value", [3, {}, Memory], ids=["number", "dict", "class"])
def test_invalid_cache_is_a_configuration_error(value):
    with pytest.raises(ConfigurationError, match="get_many and set_many"):
        client(value).classify("security", CHOICES)


@pytest.mark.parametrize(
    "derive",
    [lambda ai: ai.for_partition("acme"), lambda ai: ai.with_limits(max_requests=1)],
    ids=["for_partition", "with_limits"],
)
def test_derived_clients_keep_the_cache(cache, derive):
    assert derive(client(cache)).cache is cache


def test_traces_stay_out_of_a_custom_cache(cache, tmp_path):
    path = tmp_path / "local.sqlite"
    client(cache, cache_path=str(path)).classify("security", CHOICES)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT DISTINCT kind FROM entries").fetchall() == [("trace",)]


def test_purge_leaves_a_custom_cache_alone(cache):
    ai = client(cache)
    ai.classify("security", CHOICES)
    ai.purge()
    assert len(cache) == 1


class Table(dg.ConfigurableResource):
    """Connects during Dagster's resource setup, like a database client would."""

    name: str
    _rows: Memory | None = PrivateAttr(default=None)

    def setup_for_execution(self, context):
        self._rows = TABLES[self.name]

    def get_many(self, scope, keys):
        return self._rows.get_many(scope, keys)

    def set_many(self, scope, entries):
        self._rows.set_many(scope, entries)


TABLES = {}


def materialize(ai, **options):
    @dg.asset(partitions_def=options.pop("partitions_def", None))
    def team(context, ai: dg.ResourceParam[AI]):
        bound = ai.for_partition(context.partition_key) if context.has_partition_key else ai
        return bound.classify("security", CHOICES)

    defs = dg.Definitions(assets=[team], resources={"ai": ai})
    return defs.resolve_implicit_global_asset_job_def().execute_in_process(**options)


def test_dagster_sets_up_a_cache_resource(cache, monkeypatch, sent):
    monkeypatch.setitem(TABLES, "predictions", cache)
    monkeypatch.setenv("CACHE_TABLE", "predictions")
    ai = client(Table(name=dg.EnvVar("CACHE_TABLE")))
    for _ in range(2):
        assert materialize(ai).output_for_node("team") == "security"
    assert len(sent) == 1


def test_partitioned_client_keeps_the_initialized_cache(cache, monkeypatch):
    monkeypatch.setitem(TABLES, "predictions", cache)
    accounts = dg.StaticPartitionsDefinition(["acme"])
    materialize(client(Table(name="predictions")), partitions_def=accounts, partition_key="acme")
    assert cache.scopes == {client(cache, account="acme").cache_scope}


# Built-in storage


def test_sqlite_stores_each_answer_as_it_finishes(tmp_path):
    path = str(tmp_path / "cache.sqlite")
    settings = dict(decision_model="model", cache_path=path)
    counts = []

    class Watching(Model):
        def invoke(self, request):
            with sqlite3.connect(path) as db:
                query = "SELECT count(*) FROM entries WHERE kind='cache'"
                counts.append(db.execute(query).fetchone()[0])
            return super().invoke(request)

    class Watched(AI):
        def adapters(self):
            return {"model": Watching("1", 0.0)}

    Watched(**settings, concurrency=1).classify.map(["billing 1", "billing 2"], CHOICES)
    assert counts == [0, 1]
