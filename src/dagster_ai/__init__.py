"""AI operations for data pipelines in Dagster."""

from .adapters import Adapter, DecisionAdapter, Embedder, Generator, Jev, StructuredGenerator
from .backends.extraction import CalOnEvents, GLiNER2Relations
from .backends.local import Sam3, SeasonalNaive, TimesFM
from .client import AI, chunk
from .component import ExtractComponent, extraction_asset, report
from .components.cast import CastComponent
from .components.classify import ClassifyComponent
from .components.decide import DecideComponent
from .components.embed import EmbedComponent
from .components.generate import GenerateComponent
from .components.label import LabelComponent
from .components.prompt import PromptComponent
from .components.redact import RedactComponent
from .components.score import ScoreComponent
from .components.summarize import SummarizeComponent
from .inputs import DecisionInput
from .ops import (
    cast,
    classify,
    decide,
    embed,
    extract,
    generate,
    label,
    prompt,
    rank,
    redact,
    score,
    summarize,
)
from .ranking import Ranked
from .redaction import PrivacyFilter, SensitiveDataError, SpanDetector
from .retrieval import Passage, pack, retrieve
from .specialists import Box, Document, Estimate, Image, Mask, Page, Track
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

__all__ = [
    "Sam3",
    "SeasonalNaive",
    "TimesFM",
    "GLiNER2Relations",
    "CalOnEvents",
    "Adapter",
    "Box",
    "Document",
    "Estimate",
    "Image",
    "Mask",
    "Page",
    "Ranked",
    "Track",
    "rank",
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
    "decide",
    "classify",
    "label",
    "embed",
]
__all__ += [
    "EmbedComponent",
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
