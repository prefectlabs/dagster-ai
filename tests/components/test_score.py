import pytest

from dagster_ai import AI, ConfigurationError, ScoreComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_score_and_confidence_are_separate(run_component):
    rows, meta = run_component(
        ScoreComponent(**ScoreComponent.example),
        AI(decision_model="fixture:decisions-v1"),
        [{"report": x} for x in ["All clear", "Outage", None]],
    )
    assert [(r["severity"], r["confidence"]) for r in rows] == [
        (0.0, 1.0),
        (2.0, 1.0),
        (None, None),
    ]
    assert meta["ai/generation_calls"] == 0


@pytest.mark.parametrize("levels", [[], ["only"], ["low", "low"], ["low", ""]])
def test_bad_scale(levels):
    with pytest.raises(ConfigurationError):
        ScoreComponent(**(ScoreComponent.example | dict(levels=levels)))


def test_scoring_requires_capability(run_component):
    with pytest.raises(ConfigurationError, match="missing score"):
        run_component(
            ScoreComponent(**ScoreComponent.example),
            AI(decision_model="fixture:local-routing-v3"),
            [{"report": "All clear"}],
        )
