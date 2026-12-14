"""AI operations for data pipelines in Dagster."""

from .adapters import Adapter, DecisionAdapter, Embedder, Generator, Jev, StructuredGenerator
from .backends.local import Sam3, SeasonalNaive, TimesFM
from .client import AI, chunk
from .component import ExtractComponent, extraction_asset, report
from .components.cast import CastComponent
from .components.classify import ClassifyComponent
from .components.decide import DecideComponent
from .components.embed import EmbedComponent
from .components.enrich import EnrichComponent
from .components.generate import GenerateComponent
from .components.label import LabelComponent
from .components.prompt import PromptComponent
from .components.redact import RedactComponent
from .components.score import ScoreComponent
from .components.summarize import SummarizeComponent
from .inputs import DecisionInput
from .redaction import PrivacyFilter, SensitiveDataError, SpanDetector
from .retrieval import Passage, pack, retrieve
from .specialists import Box, Document, Estimate, Image, Mask, Page, Ranked, Track
from .telemetry import metadata_for
from .types import (
    BudgetExceeded,
    Chunk,
    Citation,
    ConfigurationError,
    ContextError,
    Decision,
    ExecutionError,
    InvalidResponse,
    Reply,
    Request,
    Source,
    Stats,
    TransientError,
    Unresolved,
    Vector,
)

# Compatibility for the original explicit import. New code uses dagster_ai.types.
from .types import Rubric as Rubric

estimate = AI.estimate
forecast = AI.forecast
locate = AI.locate
parse = AI.parse
rerank = AI.rerank
segment = AI.segment
track = AI.track
cast = AI.cast
classify = AI.classify
decide = AI.decide
embed = AI.embed
enrich = AI.enrich
extract = AI.extract
generate = AI.generate
label = AI.label
prompt = AI.prompt
redact = AI.redact
score = AI.score
summarize = AI.summarize

__all__ = [
    "Sam3",
    "SeasonalNaive",
    "TimesFM",
    "Adapter",
    "Box",
    "Document",
    "Estimate",
    "Image",
    "Mask",
    "Page",
    "Ranked",
    "Track",
    "estimate",
    "forecast",
    "locate",
    "parse",
    "rerank",
    "segment",
    "track",
    "AI",
    "prompt",
    "generate",
    "redact",
    "SensitiveDataError",
    "PrivacyFilter",
    "SpanDetector",
    "Passage",
    "pack",
    "retrieve",
    "Decision",
    "DecisionInput",
    "score",
    "cast",
    "summarize",
    "metadata_for",
    "chunk",
    "Source",
    "Citation",
    "Chunk",
    "Vector",
    "Request",
    "Reply",
    "Stats",
    "ConfigurationError",
    "ContextError",
    "ExecutionError",
    "TransientError",
    "InvalidResponse",
    "BudgetExceeded",
    "Unresolved",
    "DecisionAdapter",
    "Generator",
    "Embedder",
    "Jev",
    "StructuredGenerator",
    "extract",
    "enrich",
    "decide",
    "classify",
    "label",
    "embed",
]
__all__ += [
    "EmbedComponent",
    "EnrichComponent",
    "GenerateComponent",
    "PromptComponent",
    "CastComponent",
    "SummarizeComponent",
    "ScoreComponent",
    "ClassifyComponent",
    "DecideComponent",
    "LabelComponent",
    "RedactComponent",
    "ExtractComponent",
    "extraction_asset",
    "report",
]
