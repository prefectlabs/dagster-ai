"""Exact model bindings. Provider imports and credentials are deferred to execution."""

from functools import lru_cache

from ..adapters import Adapter


@lru_cache(maxsize=64)
def native(name: str, operation: str = "") -> Adapter | None:
    if name == "cloudflare:@cf/cloudflare/clairic":
        from .clairic import Clairic

        return Clairic(name)
    if name in {"perplexity:pplx-decider-v1.3", "perplexity:pplx-decider-flash-v1.3"}:
        from .remote import Decider

        return Decider(name)
    if name in {"cohere:rerank-v5.0-fast", "cohere:rerank-v5.0-pro"}:
        from .remote import Cohere

        return Cohere(name)
    if name in {"mistral:mistral-ocr-latest", "mistral:mistral-ocr-4-0", "mistral:mistral-ocr-4-1"}:
        from .remote import Mistral

        return Mistral(name)
    if name == "typesafe:jev-1.14.0" and operation == "box":
        from .jev import JevBox

        return JevBox(name)
    return None
