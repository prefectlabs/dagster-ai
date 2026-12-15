"""One local demo tenant. Version every staged value and explicitly approve a snapshot."""

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

import dagster as dg
import duckdb
from pydantic import TypeAdapter

from dagster_ai.types import digest

ROOT = Path(os.environ.get("CONTEXT_HOME", Path(__file__).resolve().parents[2] / ".state"))
DEFAULT = dict(
    criterion="Did the owner explicitly agree to this task?",
    message="empty",
    policy="friday",
    call="original",
)
PARENTS = {
    "transcripts": [],
    "account_messages": [],
    "follow_ups": ["transcripts"],
    "commitment_status": ["follow_ups", "account_messages"],
    "reminder_queue": ["commitment_status"],
    "turn_vectors": ["transcripts"],
}


@contextmanager
def db():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT / "store.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        con = duckdb.connect(str(ROOT / "demo.duckdb"))
        try:
            con.execute("BEGIN")
            con.execute(
                "CREATE TABLE IF NOT EXISTS settings(account VARCHAR PRIMARY KEY,value VARCHAR)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS versions(account VARCHAR,asset VARCHAR,run VARCHAR,stamp VARCHAR,payload VARCHAR,created TIMESTAMP DEFAULT current_timestamp,PRIMARY KEY(account,asset,run))"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS checked(account VARCHAR PRIMARY KEY,run VARCHAR)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS approved(account VARCHAR PRIMARY KEY,run VARCHAR,stamp VARCHAR,payload VARCHAR)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS handles(id VARCHAR PRIMARY KEY,account VARCHAR,stamp VARCHAR,state VARCHAR)"
            )
            yield con
            con.execute("COMMIT")
        finally:
            con.close()


def settings(account, con=None):
    if con is None:
        with db() as c:
            return settings(account, c)
    row = con.execute("SELECT value FROM settings WHERE account=?", [account]).fetchone()
    if not row:
        return DEFAULT.copy()
    stored = json.loads(row[0])
    return {key: stored.get(key, value) for key, value in DEFAULT.items()}


def change(account, **kwargs):
    with db() as con:
        state = settings(account, con)
        state.update(kwargs)
        con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", [account, json.dumps(state)])


def fingerprint(account, asset, state):
    keys = {
        "transcripts": ["call"],
        "account_messages": ["message"],
        "follow_ups": ["call", "criterion"],
        "commitment_status": ["call", "criterion", "message"],
        "reminder_queue": list(DEFAULT),
        "turn_vectors": ["call"],
    }
    return digest(["demo-v2", account, asset, {k: state[k] for k in keys[asset]}])


def latest(con, account, asset):
    return con.execute(
        "SELECT run,stamp,payload FROM versions WHERE account=? AND asset=? ORDER BY created DESC LIMIT 1",
        [account, asset],
    ).fetchone()


def current(con, account, asset):
    row = latest(con, account, asset)
    return row if row and row[1] == fingerprint(account, asset, settings(account, con)) else None


class LocalIO(dg.IOManager):
    def __init__(self):
        self.reads = {}

    def handle_output(self, context, obj):
        if not context.has_asset_key:
            return
        account = context.partition_key
        asset = context.asset_key.to_user_string()
        data = TypeAdapter(context.dagster_type.typing_type).dump_json(obj).decode()
        with db() as con:
            for parent in PARENTS[asset]:
                row = current(con, account, parent)
                if not row or self.reads.get((account, parent)) != row[0]:
                    raise ValueError("stale upstream version")
            stamp = fingerprint(account, asset, settings(account, con))
            con.execute(
                "INSERT INTO versions(account,asset,run,stamp,payload) VALUES (?,?,?,?,?)",
                [account, asset, context.run_id, stamp, data],
            )
            if asset in ("follow_ups", "commitment_status", "reminder_queue"):
                con.execute("DELETE FROM approved WHERE account=?", [account])
        context.add_output_metadata({"rows": len(obj), "input_version": stamp[:16]})

    def load_input(self, context):
        account = context.partition_key
        asset = context.asset_key.to_user_string()
        with db() as con:
            row = current(con, account, asset)
        if not row:
            raise ValueError("missing or stale " + asset)
        self.reads[account, asset] = row[0]
        return TypeAdapter(context.dagster_type.typing_type).validate_json(row[2])
