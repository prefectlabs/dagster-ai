"""All standalone operations, including those that need a specialized model.

Each operation also runs on a configured AI client and as an AI.asset factory.
"""

from .client import AI

cast = AI.cast
classify = AI.classify
decide = AI.decide
embed = AI.embed
estimate = AI.estimate
extract = AI.extract
forecast = AI.forecast
generate = AI.generate
label = AI.label
locate = AI.locate
parse = AI.parse
prompt = AI.prompt
rank = AI.rank
sample = AI.sample
redact = AI.redact
score = AI.score
segment = AI.segment
sentiment = AI.sentiment
summarize = AI.summarize
track = AI.track

__all__ = [
    "cast",
    "classify",
    "decide",
    "embed",
    "estimate",
    "extract",
    "forecast",
    "generate",
    "sample",
    "label",
    "locate",
    "parse",
    "prompt",
    "rank",
    "redact",
    "score",
    "segment",
    "sentiment",
    "summarize",
    "track",
]
