import pytest

from dagster_ai import AI, ConfigurationError, SummarizeComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def test_one_summary_per_row(run_component):
    source = [{"report": r} for r in ["Done. All clear.", None, "Outage. Investigating."]]
    rows, meta = run_component(
        SummarizeComponent(**SummarizeComponent.example), AI(llm="fixture:text-v1"), source
    )
    assert [r["summary"] for r in rows] == ["Done.", None, "Outage."]
    assert meta["ai/generation_calls"] == 2
    assert "Investigating" not in str(meta)


def test_requires_a_language_model(run_component):
    with pytest.raises(ConfigurationError):
        run_component(
            SummarizeComponent(**SummarizeComponent.example),
            AI(decision_model="fixture:decisions-v1"),
            [{"report": "All clear."}],
        )
