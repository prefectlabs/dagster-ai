import pytest
from pydantic import ValidationError

from dagster_ai import AI, DecideComponent, Unresolved

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_three_outcomes_and_null_input(run_component):
    rows, meta = run_component(
        DecideComponent(**DecideComponent.example),
        AI(decision_model="fixture:decisions-v1"),
        [{"text": text} for text in ["No", "Unsure", "I'll send it", None]],
    )
    assert [r["agreed"] for r in rows] == [False, None, True, None]
    assert [r["p_yes"] for r in rows] == [0.02, 0.5, 0.98, None]
    assert meta["ai/generation_calls"] == 0
    assert meta["ai/null_inputs"] == 1


@pytest.mark.parametrize("column", ["", "p_yes"])
def test_probability_does_not_weaken_required_answers(run_component, column):
    config = DecideComponent.example | dict(nullable=False, probability_column=column)
    with pytest.raises(Unresolved):
        run_component(
            DecideComponent(**config),
            AI(decision_model="fixture:decisions-v1"),
            [{"text": "unsure"}],
        )


@pytest.mark.parametrize(
    "bad", [dict(question=" "), dict(probability_column="agreed"), dict(retry_uncertain=True)]
)
def test_invalid_form(bad):
    with pytest.raises(ValidationError):
        DecideComponent(**(DecideComponent.example | bad))
