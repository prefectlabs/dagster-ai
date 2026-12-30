"""Look up list prices in US dollars. Prices ship with genai-prices and need no network."""

from genai_prices import Usage, calc_price
from pydantic_ai.models import parse_model_id


def price(name: str, usage, reported: str | None = None, context=None) -> float | None:
    """Price usage for a provider:model ID, or return None when no price is listed.

    The model that a provider reports is tried first because an alias can move between
    models with different prices.
    """
    provider, requested = parse_model_id(name)
    if not provider:
        return None
    for model in dict.fromkeys((reported, requested)):
        if not model:
            continue
        try:
            found = calc_price(usage, model, provider_id=provider, price_context=context)
        except (LookupError, ValueError):
            continue
        return float(found.total_price)
    return None


def listed(name: str) -> bool:
    return price(name, Usage(input_tokens=0, output_tokens=0)) is not None
