"""Exact model bindings. Provider imports and credentials are deferred to execution."""

from functools import lru_cache

from ..adapters import Adapter

# The first example for each capability is also used in configuration errors.
CLAIRIC = "cloudflare:@cf/cloudflare/clairic"
JEV_BOX = "typesafe:jev-1.14.0"
MODEL_IDS = {
    "estimate": (CLAIRIC,),
    "fields": (CLAIRIC,),
    "locate": ("perplexity:pplx-decider-v1.3", "perplexity:pplx-decider-flash-v1.3"),
    "box": (JEV_BOX,),
    "rank": ("cohere:rerank-v5.0-fast", "cohere:rerank-v5.0-pro"),
    "parse": ("mistral:mistral-ocr-4-1", "mistral:mistral-ocr-4-0", "mistral:mistral-ocr-latest"),
}
_LOCAL = {
    "forecast": "Register SeasonalNaive or TimesFM from dagster_ai.backends.local in AI.adapters().",
    "segment": "Register Sam3 from dagster_ai.backends.local with a video model and processor.",
    "track": "Register Sam3 from dagster_ai.backends.local with a video model and processor.",
}
NATIVE_CAPABILITIES = set(MODEL_IDS) | set(_LOCAL)


def guidance(capability: str) -> str:
    if capability in _LOCAL:
        return _LOCAL[capability]
    if capability not in MODEL_IDS:
        return ""
    task = {
        "estimate": "Cloudflare Clairic for bounded prediction quantiles",
        "fields": "Cloudflare Clairic for flat records",
        "locate": "Perplexity Decider for exact text spans",
        "box": "TypeSafe Jev for an image bounding box (install dagster-ai[typesafe])",
        "parse": "Mistral OCR for PDF pages",
        "rank": "a language model, a decision model with score, or Cohere Rerank",
    }[capability]
    return f"Use {task}. Example model ID: {MODEL_IDS[capability][0]}."


@lru_cache(maxsize=64)
def native(name: str, operation: str = "") -> Adapter | None:
    if name == CLAIRIC:
        from .clairic import Clairic

        return Clairic(name)
    if name in MODEL_IDS["locate"]:
        from .remote import Decider

        return Decider(name)
    if name in MODEL_IDS["rank"]:
        from .remote import Cohere

        return Cohere(name)
    if name in MODEL_IDS["parse"]:
        from .remote import Mistral

        return Mistral(name)
    if name == JEV_BOX and operation == "box":
        from .jev import JevBox

        return JevBox(name)
    return None
