import pytest

from dagster_ai import AI

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_marvin_has_a_hundred_lines_per_client_without_starting_inference(tmp_path):
    cache = tmp_path / "cache.sqlite"
    ai = AI(cache_path=str(cache))
    first = [ai.marvin() for _ in range(100)]
    assert len(set(first)) == 100
    assert AI().marvin() == first[0]
    assert {ai.marvin() for _ in range(100)} == set(first)
    assert not cache.exists()


def test_marvin_reacts_to_classification_and_cache_hits_without_adding_requests():
    ai = AI(models=["fixture:decisions-v1"])
    choices = ["positive", "negative"]
    mood = ai.marvin()
    assert mood == "I feel terrible. Thank you for asking."
    assert ai.classify(mood, choices) == "negative"
    assert ai.marvin() == "You needed a model to work that out?"
    assert ai.classify(mood, choices) == "negative"
    assert ai.marvin() == "You've cached my misery."
    assert (ai.stats.calls, ai.stats.hits) == (1, 1)
