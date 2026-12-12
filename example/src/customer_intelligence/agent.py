"""In-process capability adapter for an offline agent. No generic Dagster tool."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import dagster as dg

from .runner import run
from .storage import current, db, fingerprint, settings


class ReminderTools:
    def __init__(self, allowed):
        self._allowed = frozenset(allowed)
        self._workers = ThreadPoolExecutor(max_workers=1)
        self._pending = {}

    def _authorize(self, account):
        if account not in self._allowed or account not in ("acme", "juniper"):
            raise PermissionError("account unavailable")

    def read(self, account):
        self._authorize(account)
        with db() as con:
            row = con.execute(
                "SELECT run,stamp,payload FROM approved WHERE account=?", [account]
            ).fetchone()
            if not row or row != current(con, account, "reminder_queue"):
                return {"fresh": False, "reason": "stale or unapproved"}
            with dg.DagsterInstance.get() as instance:
                record = instance.get_run_by_id(row[0])
                if not record or record.status != dg.DagsterRunStatus.SUCCESS:
                    return {"fresh": False, "reason": "run incomplete"}
            return dict(
                fresh=True,
                run=row[0],
                version=row[1],
                result=[
                    dict(
                        owner=item["owner"],
                        task=item["task"],
                        due=item["due"],
                        evidence={
                            key: item["evidence"][key]
                            for key in ("source_id", "version", "start", "end")
                        },
                    )
                    for item in json.loads(row[2])
                ],
            )

    def refresh(self, account, destination="reminder_queue"):
        self._authorize(account)
        if destination != "reminder_queue":
            raise PermissionError("destination unavailable")
        with db() as con:
            stamp = fingerprint(account, destination, settings(account, con))
            active = con.execute(
                "SELECT id FROM handles WHERE account=? AND stamp=? AND state='running'",
                [account, stamp],
            ).fetchone()
            if active:
                return active[0]
            approved = con.execute(
                "SELECT run,stamp,payload FROM approved WHERE account=?", [account]
            ).fetchone()
            if approved and approved == current(con, account, destination):
                with dg.DagsterInstance.get() as instance:
                    prior = instance.get_run_by_id(approved[0])
                if prior and prior.status == dg.DagsterRunStatus.SUCCESS:
                    con.execute(
                        "INSERT OR IGNORE INTO handles VALUES (?,?,?,'success')",
                        [approved[0], account, stamp],
                    )
                    return approved[0]
            if not current(con, account, "follow_ups"):
                raise ValueError("operator must rebuild upstream")
            selection = "policy" if current(con, account, "commitment_status") else "messages"
            handle = str(uuid4())
            con.execute("INSERT INTO handles VALUES (?,?,?,'running')", [handle, account, stamp])
        self._pending[handle] = self._workers.submit(self._execute, handle, account, selection)
        return handle

    @staticmethod
    def _execute(handle, account, selection):
        status = "failed"
        try:
            result = run(account, selection, run_id=handle)
            status = "success"
            return result
        finally:
            with db() as con:
                con.execute("UPDATE handles SET state=? WHERE id=?", [status, handle])

    def poll(self, account, handle):
        self._authorize(account)
        with db() as con:
            row = con.execute(
                "SELECT state FROM handles WHERE account=? AND id=?", [account, handle]
            ).fetchone()
        if not row:
            raise PermissionError("handle unavailable")
        return row[0]
