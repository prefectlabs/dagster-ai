"""Build one Dagster asset from a public operation signature."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from inspect import BoundArguments, Parameter, Signature
from typing import Any, Protocol, Self, TypedDict, Unpack

import dagster as dg
from typing_extensions import TypeForm

from .operations import Operation
from .signatures import ErrorMode, SentimentMode
from .tools import Tool

Upstream = dg.AssetsDefinition | dg.AssetKey | dg.SourceAsset | dg.AssetSpec | str


class _BaseOptions(TypedDict, total=False):
    group_name: str | None
    partitions_def: dg.PartitionsDefinition | None
    kinds: set[str] | None
    tags: Mapping[str, str] | None
    io_manager_key: str | None


class _Options(_BaseOptions, total=False):
    description: str | None


class _DecisionOptions(_Options, total=False):
    instructions: str
    details: bool
    model: str | None
    fallback: str
    retry_uncertain: bool | None
    on_error: ErrorMode


class _LabelOptions(_DecisionOptions, total=False):
    key: Callable | None
    question: str | None
    threshold: float | None


class _ClassifyOptions(_LabelOptions, total=False):
    nullable: bool
    min_confidence: float | None


class _Mapped(Protocol):
    @property
    def map(self) -> Self: ...


class _Classify(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        choices: Sequence | TypeForm[Any],
        *,
        name: str,
        **kw: Unpack[_ClassifyOptions],
    ) -> dg.AssetsDefinition: ...


class _Match(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        candidates: Upstream | Sequence,
        *,
        key: Callable | None = ...,
        group_size: int = ...,
        min_confidence: float | None = ...,
        name: str,
        **kw: Unpack[_DecisionOptions],
    ) -> dg.AssetsDefinition: ...


class _Label(Protocol):
    def __call__(
        self,
        data: Upstream,
        labels: Sequence | TypeForm[Any],
        *,
        name: str,
        **kw: Unpack[_LabelOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        labels: Sequence | TypeForm[Any],
        *,
        name: str,
        flatten: bool = ...,
        **kw: Unpack[_LabelOptions],
    ) -> dg.AssetsDefinition: ...


class _Score(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        levels: Sequence[str],
        *,
        name: str,
        question: str | None = ...,
        min_confidence: float | None = ...,
        **kw: Unpack[_DecisionOptions],
    ) -> dg.AssetsDefinition: ...


class _Sentiment(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        *,
        name: str,
        mode: SentimentMode = ...,
        min_confidence: float | None = ...,
        **kw: Unpack[_DecisionOptions],
    ) -> dg.AssetsDefinition: ...


class _Decide(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        question: str | None = ...,
        *,
        name: str,
        threshold: float | None = ...,
        nullable: bool = ...,
        **kw: Unpack[_DecisionOptions],
    ) -> dg.AssetsDefinition: ...


class _Redact(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        *,
        name: str,
        terms: Iterable[str] = ...,
        detector: object = ...,
        question: str | None = ...,
        threshold: float | None = ...,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class _Embed(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        *,
        name: str,
        input_type: str = ...,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class _Summarize(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        *,
        name: str,
        instructions: str = ...,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class _GenerationOptions(_Options, total=False):
    model: str | None
    decision_model: str | None


class _StructuredOptions(_GenerationOptions, total=False):
    instructions: str
    field_models: Mapping[str, str]
    field_inputs: Mapping[str, list[str]]
    questions: Mapping[str, str]
    generator: str
    llm: str


class _CastOptions(_StructuredOptions, total=False):
    # Closed result types delegate to decide, classify, or label.
    min_confidence: float | None
    threshold: float | None
    fallback: str
    retry_uncertain: bool | None
    on_error: ErrorMode
    key: Callable | None
    question: str | None


class _Extract(Protocol):
    def __call__(
        self, data: Upstream, output: type = ..., *, name: str, **kw: Unpack[_StructuredOptions]
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        output: type = ...,
        *,
        name: str,
        flatten: bool = ...,
        **kw: Unpack[_StructuredOptions],
    ) -> dg.AssetsDefinition: ...


class _Cast(Protocol):
    def __call__(
        self,
        data: Upstream,
        target: TypeForm[Any] = ...,
        *,
        name: str,
        **kw: Unpack[_CastOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        target: TypeForm[Any] = ...,
        *,
        name: str,
        flatten: bool = ...,
        **kw: Unpack[_CastOptions],
    ) -> dg.AssetsDefinition: ...


class _PromptOptions(_GenerationOptions, total=False):
    tools: list[Tool] | None
    max_turns: int
    agent_retries: int


class _Prompt(Protocol):
    def __call__(
        self,
        instructions: str,
        result_type: TypeForm[Any] = ...,
        *,
        context: Upstream | None = ...,
        name: str,
        **kw: Unpack[_PromptOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        result_type: TypeForm[Any] = ...,
        *,
        instructions: str,
        context: Upstream | None = ...,
        name: str,
        flatten: bool = ...,
        **kw: Unpack[_PromptOptions],
    ) -> dg.AssetsDefinition: ...


class _Sample(Protocol):
    def __call__(
        self,
        target: type = ...,
        n: int = ...,
        instructions: str = ...,
        *,
        vary_by: str | None = ...,
        context: Upstream | None = ...,
        name: str,
        **kw: Unpack[_GenerationOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        target: type = ...,
        n: int = ...,
        *,
        instructions: str = ...,
        vary_by: str | None = ...,
        context: Upstream | None = ...,
        name: str,
        flatten: bool = ...,
        **kw: Unpack[_GenerationOptions],
    ) -> dg.AssetsDefinition: ...


class _Estimate(_Mapped, Protocol):
    def __call__(
        self,
        data: Upstream,
        question: str,
        *,
        bounds: tuple[float, float],
        name: str,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class _Forecast(Protocol):
    def __call__(
        self,
        history: Upstream,
        *,
        horizon: int,
        name: str,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        history: Upstream,
        *,
        horizon: int,
        name: str,
        model: str | None = ...,
        flatten: bool = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class _Parse(_Mapped, Protocol):
    def __call__(
        self, pdf: Upstream, *, name: str, model: str | None = ..., **kw: Unpack[_Options]
    ) -> dg.AssetsDefinition: ...


class _Locate(Protocol):
    def __call__(
        self,
        data: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        flatten: bool = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...


class _Segment(Protocol):
    def __call__(
        self,
        image: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        image: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        flatten: bool = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...


class _Track(Protocol):
    def __call__(
        self,
        frames: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        frames: Upstream,
        description: str,
        *,
        name: str,
        model: str | None = ...,
        flatten: bool = ...,
        **kw: Unpack[_BaseOptions],
    ) -> dg.AssetsDefinition: ...


class _Rank(Protocol):
    def __call__(
        self,
        data: Upstream,
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable | None = ...,
        name: str,
        k: int | None = ...,
        details: bool = ...,
        model: str | None = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...
    def map(
        self,
        data: Upstream,
        *,
        query: str | None = ...,
        instructions: str | None = ...,
        key: Callable | None = ...,
        name: str,
        k: int | None = ...,
        details: bool = ...,
        model: str | None = ...,
        flatten: bool = ...,
        **kw: Unpack[_Options],
    ) -> dg.AssetsDefinition: ...


class AssetFactories:
    """Define assets that run with the project's ai resource at materialization."""

    classify: _Classify
    match: _Match
    label: _Label
    score: _Score
    sentiment: _Sentiment
    decide: _Decide
    redact: _Redact
    embed: _Embed
    summarize: _Summarize
    extract: _Extract
    cast: _Cast
    prompt: _Prompt
    sample: _Sample
    estimate: _Estimate
    forecast: _Forecast
    parse: _Parse
    locate: _Locate
    segment: _Segment
    track: _Track
    rank: _Rank

    def __init__(self, client):
        for name, operation in vars(client).items():
            if isinstance(operation, Operation):
                factory = _factory(name, operation, mapped=False)
                factory.map = _factory(name, operation, mapped=True)
                setattr(self, name, factory)


def _factory(operation_name, operation, *, mapped):
    public = operation.mapped if mapped else operation.single
    over = operation.over
    # Data and context both name upstream assets. Only context is optional.
    # Candidates can be an upstream asset or a list in the definition.
    sources = {
        parameter: key
        for parameter, key in (
            (over, "value"),
            ("context", "background"),
            ("candidates", "candidates"),
        )
        if parameter in public.parameters
    }
    # Operation arguments take precedence, e.g. locate's description.
    options = _Options.__annotations__.keys() - public.parameters.keys()

    def define(*args, name: str, **kwargs) -> dg.AssetsDefinition:
        config = {key: kwargs.pop(key) for key in options if key in kwargs}
        bound = public.bind(*args, **kwargs)
        ins = {}
        upstream_inputs = {}
        for parameter, key in sources.items():
            if parameter == "candidates" and not isinstance(bound.arguments[parameter], Upstream):
                continue
            upstream = bound.arguments.pop(parameter, None)
            if upstream is not None:
                ins[key] = dg.AssetIn(key=dg.AssetKey.from_coercible_or_definition(upstream))
                upstream_inputs[parameter] = key
            elif parameter == over:
                raise TypeError(f"expected an upstream asset for {over!r}")
        kinds = set(config.pop("kinds", None) or ())
        prefix = "dagster/kind/"
        tagged = {k.removeprefix(prefix) for k in config.get("tags") or {} if k.startswith(prefix)}
        if len(kinds | tagged) < 3:
            kinds.add("AI")

        @dg.asset(
            name=name,
            ins=ins,
            required_resource_keys={"ai"},
            kinds=kinds,
            **config,
        )
        def compute(context, **inputs):
            call = getattr(context.resources.ai, operation_name)
            values = {parameter: inputs[key] for parameter, key in upstream_inputs.items()}
            resolved = BoundArguments(public, {**bound.arguments, **values})
            return (call.map if mapped else call)(*resolved.args, **resolved.kwargs)

        return compute

    params = dict(public.parameters)
    if over in params:
        params[over] = params[over].replace(annotation=Upstream)
    if "context" in params:
        params["context"] = params["context"].replace(annotation=Upstream | None)
    if "candidates" in params:
        params["candidates"] = params["candidates"].replace(annotation=Upstream | Sequence)
    extra = [p for p in params.values() if p.kind == Parameter.VAR_KEYWORD]
    params = {k: p for k, p in params.items() if p not in extra}
    params["name"] = Parameter("name", Parameter.KEYWORD_ONLY, annotation=str)
    for key, annotation in _Options.__annotations__.items():
        if key in options:
            params[key] = Parameter(
                key, Parameter.KEYWORD_ONLY, default=None, annotation=annotation
            )
    define.__signature__ = Signature(
        [*params.values(), *extra], return_annotation=dg.AssetsDefinition
    )
    define.__name__ = operation_name + (".map" if mapped else "")
    define.__doc__ = operation.execute.__doc__
    return define
