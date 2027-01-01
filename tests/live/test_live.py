"""Check the documented results against the default models."""

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from dagster_ai import AI, BudgetExceeded

pytestmark = pytest.mark.live

VENDORS = ["Amazon", "Amazon Web Services", "Delta Air Lines", "Delta Dental"]
CHARGES = {
    "AWS EMEA": "Amazon Web Services",
    "DELTA 0062341 ATLANTA": "Delta Air Lines",
    "JOES PIZZA NYC": None,
}


def test_match(ai):
    assert ai.match.map(list(CHARGES), VENDORS).outputs() == list(CHARGES.values())


def test_match_returns_the_original_record(ai):
    records = [{"id": i, "name": name} for i, name in enumerate(VENDORS)]
    assert ai.match("AWS EMEA", records, key=lambda v: v["name"]) is records[1]


def test_match_in_a_list_longer_than_one_group(ai):
    others = [f"{city} {trade}" for city in CITIES for trade in TRADES]
    # The right answers land in different groups.
    vendors = [*VENDORS[:2], *others, *VENDORS[2:]]
    assert len(vendors) > 200
    assert ai.match.map(list(CHARGES), vendors).outputs() == list(CHARGES.values())


def test_readme_ticket(ai):
    email = "I was charged twice for order #4821. Reach me at sam@example.com"
    redacted = ai.redact(email)
    assert "sam@example.com" not in redacted
    assert ai.classify(redacted, ["Billing", "Shipping", "Other"]) == "Billing"
    assert ai.extract(redacted, int, instructions="Order numbers") == [4821]
    assert ai.summarize(redacted, instructions="Use a short issue title")


def test_cost_is_reported_in_dollars(ai):
    ai.classify("I was charged twice", ["Billing", "Shipping"])
    assert ai.stats.tokens > 0
    assert 0 < ai.stats.estimated_cost < 0.05


class SharedCache:
    """A custom cache that lives outside any one client."""

    def __init__(self):
        self.entries = {}

    def get_many(self, scope, keys):
        return {key: self.entries.get(key) for key in keys}

    def set_many(self, scope, entries):
        self.entries.update(entries)


def test_plan_matches_the_run(ai):
    cache = SharedCache()
    first, second, third = (AI(models=ai.models, max_cost=0.25, cache=cache) for _ in range(3))
    topics = ["Billing", "Shipping", "Other"]
    sample = ["I was charged twice", "My package never arrived", "What are your hours?"]
    first.classify.map(sample, topics)
    assert len(cache.entries) == 3

    tickets = [*sample, *NEW_TICKETS, NEW_TICKETS[0]]
    plan = second.preflight(second.classify.map, tickets, topics)
    assert (plan.inputs, plan.distinct, plan.cached) == (len(tickets), len(tickets) - 1, 3)
    assert plan.outstanding == len(NEW_TICKETS)
    assert second.stats.calls == 0

    answers = plan.run().outputs()
    actual = second.stats
    print(f"\nplanned {plan.requests} requests and ${plan.estimated_cost:.6f}")
    print(f"actual  {actual.calls} requests and ${actual.estimated_cost:.6f}")
    assert actual.calls == plan.requests
    assert actual.estimated_cost == pytest.approx(plan.estimated_cost, rel=0.5)
    assert len(cache.entries) == 3 + plan.outstanding

    # Another client gets the same answers from the cache alone.
    plan = third.preflight(third.classify.map, tickets, topics)
    assert (plan.complete, plan.outstanding, plan.requests) == (True, 0, 0)
    assert plan.run().outputs() == answers
    assert third.stats.calls == 0


def test_plan_covers_each_stage_of_a_record(ai):
    # The category is decided from the extracted problem, so it needs a second stage.
    class Ticket(BaseModel):
        problem: str
        team: Literal["Billing", "Shipping", "Other"] = Field(description="Which team can help")

    text = "I was charged twice for order 4821"
    plan = ai.preflight(ai.cast, text, Ticket)
    assert not plan.complete
    with pytest.raises(BudgetExceeded):
        plan.run(max_predictions=plan.outstanding)
    assert ai.stats.calls == plan.requests

    plan = ai.preflight(ai.cast, text, Ticket)
    assert plan.cached == 1 and plan.outstanding == 1
    assert plan.run(max_predictions=1).team == "Billing"
    assert ai.preflight(ai.cast, text, Ticket).outstanding == 0


NEW_TICKETS = [
    "The invoice total is wrong",
    "Please refund my last payment",
    "The tracking number does not work",
    "My order was delivered to the wrong address",
    "Do you have any job openings?",
    "My card was declined at checkout",
    "The box arrived damaged",
    "How do I change my password?",
]

CITIES = [
    "Akron", "Boise", "Camden", "Dayton", "Eugene", "Fresno", "Gary", "Helena", "Irvine", "Juneau",
    "Laredo", "Macon", "Newark", "Omaha", "Provo", "Reno", "Salem", "Tulsa", "Utica", "Waco",
]  # fmt: skip
TRADES = [
    "Plumbing", "Florists", "Roofing", "Print Shop", "Auto Glass", "Catering",
    "Office Supply", "Landscaping", "Janitorial", "Locksmiths", "Courier",
]  # fmt: skip
