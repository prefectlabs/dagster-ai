import dagster as dg

from dagster_context import Source

from .storage import settings

accounts = dg.StaticPartitionsDefinition(["acme", "juniper"])
CALL = """Priya: I’ll send Acme the security packet by Friday.
Marco: Maybe Liv could put together a migration plan?
Nia: I’ll send the new pricing by Friday."""
CONTROL = "Nia: I’ll send Juniper the pricing by Friday."


def calls(account, state):
    if state["call"] == "deleted":
        return []
    text = CALL if account == "acme" else CONTROL
    if state["call"] == "corrected":
        text = text.splitlines()[0]
    if state["call"] == "empty":
        text = "Thanks for coming."
    return [
        Source(id=account + "-17", account=account, version=state["call"], timestamp=1, text=text)
    ]


def messages(account, state):
    bodies = {
        "empty": [],
        "sent": ["Nia: I just sent Acme the pricing sheet."],
        "withdrawn": ["Nia: I withdraw the pricing offer."],
        "conflict": [
            "Nia: I just sent Acme the pricing sheet.",
            "Nia: I withdraw the pricing offer.",
        ],
    }
    return [
        Source(
            id=f"{account}-m{i}",
            version=state["message"],
            account=account,
            timestamp=2 + i,
            text=body,
        )
        for i, body in enumerate(bodies[state["message"]])
    ]


@dg.asset(partitions_def=accounts)
def transcripts(context) -> list[Source]:
    return calls(context.partition_key, settings(context.partition_key))


@dg.asset(partitions_def=accounts)
def account_messages(context) -> list[Source]:
    return messages(context.partition_key, settings(context.partition_key))
