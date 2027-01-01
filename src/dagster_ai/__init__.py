"""AI operations for data pipelines in Dagster."""

from .adapters import Adapter, DecisionAdapter, Embedder, Generator, StructuredGenerator
from .cache import PredictionCache
from .client import AI, chunk
from .component import ExtractComponent, extraction_asset, report
from .components.cast import CastComponent
from .components.classify import ClassifyComponent
from .components.decide import DecideComponent
from .components.embed import EmbedComponent
from .components.estimate import EstimateComponent
from .components.forecast import ForecastComponent
from .components.label import LabelComponent
from .components.locate import LocateComponent
from .components.match import MatchComponent
from .components.parse import ParseComponent
from .components.prompt import PromptComponent
from .components.rank import RankComponent
from .components.redact import RedactComponent
from .components.sample import SampleComponent
from .components.score import ScoreComponent
from .components.segment import SegmentComponent
from .components.sentiment import SentimentComponent
from .components.summarize import SummarizeComponent
from .components.track import TrackComponent
from .inputs import DecisionInput
from .ops import (
    cast,
    classify,
    decide,
    embed,
    extract,
    label,
    match,
    prompt,
    rank,
    redact,
    sample,
    score,
    sentiment,
    summarize,
)
from .preflight import Preflight, PreflightStage
from .ranking import Ranked
from .redaction import PrivacyFilter, SensitiveDataError, SpanDetector
from .results import MappedResult, MapResults
from .retrieval import Passage, pack, retrieve
from .specialists import Box, Document, Estimate, Image, Mask, Page, Track
from .telemetry import metadata_for
from .types import (
    BudgetExceeded,
    CacheError,
    Chunk,
    Citation,
    ConfigurationError,
    ContextError,
    Decision,
    ExecutionError,
    InvalidResponse,
    Match,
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
    "Adapter",
    "Box",
    "Document",
    "Estimate",
    "Image",
    "Mask",
    "MappedResult",
    "MapResults",
    "Page",
    "Ranked",
    "Track",
    "rank",
    "AI",
    "match",
    "Match",
    "prompt",
    "sample",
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
    "sentiment",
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
    "CacheError",
    "PredictionCache",
    "Preflight",
    "PreflightStage",
    "Unresolved",
    "DecisionAdapter",
    "Generator",
    "Embedder",
    "StructuredGenerator",
    "extract",
    "decide",
    "classify",
    "label",
    "embed",
]
__all__ += [
    "EmbedComponent",
    "SampleComponent",
    "PromptComponent",
    "CastComponent",
    "SummarizeComponent",
    "ScoreComponent",
    "ClassifyComponent",
    "DecideComponent",
    "LabelComponent",
    "RedactComponent",
    "EstimateComponent",
    "ForecastComponent",
    "LocateComponent",
    "MatchComponent",
    "ParseComponent",
    "RankComponent",
    "SegmentComponent",
    "SentimentComponent",
    "TrackComponent",
    "ExtractComponent",
    "extraction_asset",
    "report",
]
