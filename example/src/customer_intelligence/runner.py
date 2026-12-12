"""Predefined selections. Run against the same persistent instance as dg dev."""

import dagster as dg

from .pipeline import build
from .storage import settings

ALL = ["transcripts", "account_messages", "follow_ups", "commitment_status", "reminder_queue"]
SELECTIONS = {
    "build": ALL,
    "recover": ALL[2:],
    "messages": ["account_messages", *ALL[3:]],
    "policy": ALL[4:],
    "index": ["turn_vectors"],
}


def run(account, selection, *, run_id=None, component=False, expect_failure=False):
    assets = SELECTIONS[selection]
    job = build(component).resolve_implicit_global_asset_job_def()
    with dg.DagsterInstance.get() as instance:
        result = job.execute_in_process(
            instance=instance,
            partition_key=account,
            run_id=run_id,
            asset_selection=[dg.AssetKey(name) for name in assets],
            raise_on_error=False,
            tags={"context/scenario": selection, "context/account": account},
            run_config={
                "ops": {
                    "reminder_queue": {
                        "config": {"overdue_only": settings(account)["policy"] == "overdue"}
                    }
                }
            }
            if "reminder_queue" in assets
            else {},
        )
        events = {
            e.asset_key.to_user_string(): {
                k: v.value
                for k, v in e.event_specific_data.materialization.metadata.items()
                if k
                in (
                    "model_calls",
                    "generation_calls",
                    "cache_hits",
                    "rows",
                    "judgments",
                    "unresolved",
                )
            }
            for e in result.get_asset_materialization_events()
        }
        checks = {x.check_name: x.passed for x in result.get_asset_check_evaluations()}
        if result.success == expect_failure:
            raise RuntimeError(f"unexpected run result {result.run_id}: {events} {checks}")
        return dict(
            run=result.run_id,
            assets=events,
            checks=checks,
            calls=sum(e.get("model_calls", 0) for e in events.values()),
        )
