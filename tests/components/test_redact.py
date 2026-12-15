import pytest
from pydantic import ValidationError

from dagster_ai import AI, ConfigurationError, RedactComponent

pytestmark = pytest.mark.usefixtures("test_bindings")


def redact(**options):
    return RedactComponent(**(RedactComponent.example | options))


def test_masks_before_returning_and_omits_unselected_columns(run_component):
    row = {"id": 1, "question": "Email pat@example.com", "private": "internal"}
    result, meta = run_component(redact(), AI(), [row])
    assert result == [{"id": 1, "question": "Email [EMAIL]"}]
    assert row["question"] == "Email pat@example.com"
    assert meta["ai/redactions"] == 1
    assert meta["ai/model_calls"] == 0
    assert "pat@example.com" not in str(meta)


def test_combines_local_detection_and_line_policy(run_component):
    asset = redact(
        detector="fixture:pii-v1",
        question="Does this disclose a discount?",
        model_id="fixture:discounts-v1",
    )
    rows, meta = run_component(asset, AI(), [{"id": 7, "question": "Pat Lee\nDiscount?"}])
    assert rows == [{"id": 7, "question": "[PERSON]\n[PRIVATE]"}]
    assert meta["ai/generation_calls"] == 0
    assert meta["ai/decisions"] == 2
    assert meta["ai/unresolved"] == 1


@pytest.mark.parametrize(
    "options",
    [{"keep_columns": ["question"]}, {"keep_columns": ["id", "id"]}, {"model_id": "unbound"}],
)
def test_unsafe_projection_or_missing_policy(options):
    with pytest.raises(ValidationError):
        redact(**options)


def test_missing_retained_column_fails(run_component):
    with pytest.raises(ConfigurationError, match="retained"):
        run_component(redact(), AI(), [{"question": None}])
