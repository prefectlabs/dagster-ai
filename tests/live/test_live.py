"""Check the documented results against the default models."""

import pytest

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


CITIES = [
    "Akron", "Boise", "Camden", "Dayton", "Eugene", "Fresno", "Gary", "Helena", "Irvine", "Juneau",
    "Laredo", "Macon", "Newark", "Omaha", "Provo", "Reno", "Salem", "Tulsa", "Utica", "Waco",
]  # fmt: skip
TRADES = [
    "Plumbing", "Florists", "Roofing", "Print Shop", "Auto Glass", "Catering",
    "Office Supply", "Landscaping", "Janitorial", "Locksmiths", "Courier",
]  # fmt: skip
