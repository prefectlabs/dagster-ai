"""Verify routing with two classifiers and an OpenAI embedding model."""

from os import environ

from dagster_ai import AI

labels = ["billing", "other"]


def selected(ai: AI, **kwargs) -> str:
    return ai.classify("billing", labels, details=True, **kwargs).model


if __name__ == "__main__":
    first, second = environ["CLASSIFIER_MODEL"], environ["FALLBACK_MODEL"]
    ai = AI(models=["openai:text-embedding-3-large", first, second])
    assert ai.embed("billing").model == "openai:text-embedding-3-large"
    assert selected(ai) == first
    assert selected(AI(models=[second, first])) == second
    routed = AI(models=[first], operation_models={"classify": second})
    assert selected(routed) == second
    assert selected(routed, model=first) == first
    print("Ordered selection and overrides verified.")
