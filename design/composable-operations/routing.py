"""Run against the installed package to see ordered selection and overrides with OpenAI and Anthropic credentials."""

from dagster_ai import AI

first, second = "openai:gpt-6.1-terra", "anthropic:claude-sonnet-5-5"
labels = ["billing", "other"]


def selected(ai: AI, **kwargs) -> str:
    return ai.classify("billing", labels, details=True, **kwargs).model


if __name__ == "__main__":
    ai = AI(models=["openai:text-embedding-3-large", first, second])
    assert ai.embed("billing").model == "openai:text-embedding-3-large"
    assert selected(ai) == first
    assert selected(AI(models=[second, first])) == second
    routed = AI(models=[first], operation_models={"classify": second})
    assert selected(routed) == second
    assert selected(routed, model=first) == first
    print("Ordered selection and overrides verified.")
