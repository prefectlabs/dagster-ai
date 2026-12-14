"""Run against the installed package to see ordered selection and overrides offline."""

from dagster_ai import AI

first, second = "fixture:local-routing-v3", "fixture:local-routing-v4"
labels = ["billing", "other"]


def selected(ai: AI, **kwargs) -> str:
    return ai.classify("billing", labels, details=True, **kwargs).model


if __name__ == "__main__":
    ai = AI(models=["fixture:tickets-v1", first, second])
    assert ai.embed("billing").model == "fixture:tickets-v1"
    assert selected(ai) == first
    assert selected(AI(models=[second, first])) == second
    routed = AI(models=[first], operation_models={"classify": second})
    assert selected(routed) == second
    assert selected(routed, model=first) == first
    print("Ordered selection and overrides verified.")
