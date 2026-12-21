"""Turn a single synthetic email into a ticket with Dagster AI."""

from dagster_ai import AI


def build_ticket(email: str):
    ai = AI()
    redacted = ai.redact(email)
    team = ai.classify(redacted, ["Billing", "Shipping", "Other"])
    orders = ai.extract(redacted, int, instructions="Order numbers")
    summary = ai.summarize(redacted, instructions="Use a short issue title")
    return {"team": team, "orders": orders, "summary": summary}


if __name__ == "__main__":
    print(build_ticket("I was charged twice for order #4821. Reach me at sam@example.com"))
