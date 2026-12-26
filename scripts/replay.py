"""Runs hundreds of billable requests. Synthetic regression matrix. These labels come from templates, never human evaluation."""

import json
import statistics
import time
from collections import Counter

from customer_intelligence.models import Commitment
from customer_intelligence.pipeline import select, track
from pydantic import BaseModel

from dagster_ai import AI, Citation, Source, Unresolved


class Known(BaseModel):
    owner: str
    task: str
    due: str | None
    evidence: Citation


def cases():
    for i in range(20):
        owner = ["Priya", "Nia", "Ben", "June"][i % 4]
        task = f"send pricing for account {i}"
        for j, (status, updates) in enumerate(
            [
                ("open", []),
                ("completed", ["sent"]),
                ("withdrawn", ["withdraw"]),
                ("uncertain", ["sent", "withdraw"]),
                ("proposed", []),
                ("open", ["other author"]),
            ]
        ):
            key = f"{i}-{j}"
            quote = f"{owner}: I’ll {task} by Friday."
            due = "Friday"
            if status == "proposed":
                quote = f"Marco: Maybe {owner} could {task}?"
                due = None
            source = Source(id=key, version="1", text=f"Ann: Good morning.\n{quote}", timestamp=1)
            known = Known(owner=owner, task=task, due=due, evidence=source.cite(quote))
            messages = [
                Source(
                    id=f"{key}-m{k}",
                    version="1",
                    timestamp=2 + k,
                    text=f"{owner}: I {word} pricing."
                    if word != "other author"
                    else "Marco: I sent pricing.",
                )
                for k, word in enumerate(updates)
            ]
            yield known, source, messages, status


def replay(mixed):
    result = Counter()
    times = []
    ai = AI(
        field_inputs={
            "decide": ["owner", "task", "evidence"],
            "TrackedCommitment.status": ["owner", "task", "context"],
        },
    )
    for known, source, messages, status in cases():
        start = time.perf_counter()
        rows, tracked = [], []
        # The pipeline refuses evidence or a status it can't cite. Measure that here.
        try:
            if mixed:
                rows = ai.extract(source, Commitment)
            else:
                accepted = ai.decide(
                    known.model_dump(mode="json", include={"owner", "task", "evidence"}),
                    question="Did the owner explicitly agree to this task?",
                    nullable=True,
                )
                rows = [Commitment(**known.model_dump(), accepted=accepted)]
            tracked = track(ai, rows, messages)
        except Unresolved:
            result["blocked_cases"] += 1
        times.append((time.perf_counter() - start) * 1000)
        result["candidates"] += 1
        result["found"] += bool(rows)
        result["false_assignments"] += sum(
            row.owner != known.owner or (row.accepted is True and status == "proposed")
            for row in rows
        )
        result["missed_commitments"] += status != "proposed" and not any(
            row.accepted for row in rows
        )
        result["false_reminders"] += sum(
            row.owner != known.owner or status != "open" for row in select(tracked, "friday")
        )
        result["acceptance_answered"] += sum(row.accepted is not None for row in rows)
        result["uncertain_status"] += sum(row.status == "uncertain" for row in tracked)
        result["matched_expected_status"] += len(tracked) == 1 and tracked[0].status == status
    return {
        "blocked_cases": 0,
        **result,
        "requests": ai.stats.calls,
        "generations": ai.stats.generations,
        "abstentions": ai.stats.unresolved,
        "p95_ms": round(statistics.quantiles(times, n=20)[18], 3),
        "cost_per_status_match": ai.stats.estimated_cost / result["matched_expected_status"]
        if ai.stats.estimated_cost is not None and result["matched_expected_status"]
        else None,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "scope": "120 synthetic template cases per path. Live inference, no human labels.",
                "known_candidates": replay(False),
                "mixed": replay(True),
            },
            indent=2,
        )
    )
