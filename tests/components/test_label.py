import pytest

from dagster_ai import AI, ConfigurationError, LabelComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_tags_all_or_none_without_generation(run_component):
    tickets = [{"question": "Security and pricing"}, {"question": "hello"}, {"question": None}]
    rows, meta = run_component(
        LabelComponent(**LabelComponent.example), AI(decision_model="fixture:decisions-v1"), tickets
    )
    assert [r["topics"] for r in rows] == [["pricing", "security"], [], None]
    assert meta["ai/decisions"] == 6
    assert meta["ai/generation_calls"] == 0


@pytest.mark.parametrize("labels", [[], ["billing", "billing"], [""]])
def test_invalid_labels(labels):
    with pytest.raises(ConfigurationError):
        LabelComponent(**(LabelComponent.example | {"labels": labels}))


def test_fallback_must_support_label(run_component):
    with pytest.raises(ConfigurationError, match="missing label"):
        run_component(
            LabelComponent(**LabelComponent.example, fallback="fixture:text-v1"),
            AI(decision_model="fixture:decisions-v1"),
            [{"question": "billing"}],
        )
