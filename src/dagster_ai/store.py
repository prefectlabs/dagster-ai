"""Tenant-scoped cache, private trace, and atomic current-source manifest."""

import json
import sqlite3
import threading
import time
from pathlib import Path


class Store:
    def __init__(self, path, scope):
        self.lock = threading.RLock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(path or ":memory:", check_same_thread=False, timeout=15)
        self.scope = scope
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS entries(scope,kind,key,data,modified,PRIMARY KEY(scope,kind,key))"
        )

    def get(self, kind, key):
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM entries WHERE scope=? AND kind=? AND key=?",
                (self.scope, kind, key),
            ).fetchone()
            return json.loads(row[0]) if row else None

    def put(self, kind, key, data):
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?)",
                (self.scope, kind, key, json.dumps(data, allow_nan=False), time.time()),
            )

    def get_many(self, scope, keys):
        """Serve predictions from the same file as this client's traces and manifests."""
        with self.lock:
            rows = (
                self.db.execute(
                    "SELECT key, data FROM entries WHERE scope=? AND kind='cache' AND key=?",
                    (scope, key),
                ).fetchone()
                for key in keys
            )
            return dict(row for row in rows if row)

    def set_many(self, scope, entries):
        with self.lock, self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO entries VALUES (?,'cache',?,?,?)",
                [(scope, key, data, time.time()) for key, data in entries.items()],
            )

    def purge(self, before=None):
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM entries WHERE scope=? AND modified<=?",
                (self.scope, time.time() if before is None else before),
            )
