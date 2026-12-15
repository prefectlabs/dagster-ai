import pytest

from dagster_ai import AI, ClassifyComponent, ConfigurationError, Unresolved

pytestmark = pytest.mark.usefixtures("test_bindings")


def classify(**options):
    return ClassifyComponent(**(ClassifyComponent.example | options))


def test_review_uncertain_choices(run_component):
    rows, meta = run_component(
        classify(),
        AI(decision_model="fixture:decisions-v1"),
        [{"question": s} for s in ["billing and security", "unsure about billing", "hello"]],
    )
    assert [(r["team"], r["confidence"]) for r in rows] == [
        ("billing", 1.0),
        (None, 0.0),
        ("other", 1.0),
    ]
    assert meta["ai/generation_calls"] == 0


def test_fallback_retries_only_uncertain_rows(run_component):
    rows, meta = run_component(
        classify(fallback="fixture:local-routing-v3", retry_uncertain=True, confidence_column=""),
        AI(decision_model="fixture:decisions-v1"),
        [{"question": "unsure about billing"}, {"question": "security"}],
    )
    assert [r["team"] for r in rows] == ["billing", "security"]
    assert "confidence" not in rows[0]
    assert meta["ai/model_calls"] == 3
    assert meta["ai/generation_calls"] == 0


def test_required_category(run_component):
    with pytest.raises(Unresolved):
        run_component(
            classify(nullable=False),
            AI(decision_model="fixture:decisions-v1"),
            [{"question": "unsure"}],
        )


def test_no_duplicate_choices():
    with pytest.raises(ConfigurationError):
        classify(choices=["billing", "billing"])
