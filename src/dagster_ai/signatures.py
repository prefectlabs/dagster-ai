"""Public overloads for operations whose result depends on arguments or flags.

Fixed input and result types are inferred by @operation(). Both entry points
share these types and the same runtime descriptor.
"""

from collections.abc import Iterable, Sequence
from typing import Literal, Protocol, TypeVar, overload

from pydantic import BaseModel
from typing_extensions import TypeForm

from .decisions import Evidence
from .inputs import DecisionInput
from .redaction import Text
from .retrieval import Passage
from .specialists import Box, Estimate, Image, Mask, Ranked, Track
from .types import Citation, Decision, Source

V = TypeVar("V")
T = TypeVar("T", bound=BaseModel)
Input = str | Source
Document = Input | Sequence[Input]
ErrorMode = Literal["raise", "record"]
Choices = Sequence[V] | type[V]
RaiseOnly = Literal["raise"]
Subjects = TypeVar("Subjects", contravariant=True)
Questions = TypeVar("Questions", contravariant=True)
Answer = TypeVar("Answer", covariant=True)
Nullable = TypeVar("Nullable", covariant=True)
Details = TypeVar("Details", covariant=True)


class Redact(Protocol):
    def __call__(self, inputs: Text, **kw) -> Text: ...
    def map(self, inputs: Iterable[Text], **kw) -> list[Text]: ...


class Enrich(Protocol):
    def __call__(self, records: BaseModel, output: type[T], **kw) -> T: ...
    def map(self, records: Iterable[BaseModel], output: type[T], **kw) -> list[T]: ...


class Cast(Protocol):
    @overload
    def __call__(self, inputs: Document, target: TypeForm[V], **kw) -> V: ...
    @overload
    def __call__(self, inputs: Document, *, instructions: str, **kw) -> str: ...
    @overload
    def map(self, inputs: Iterable[Document], target: TypeForm[V], **kw) -> list[V]: ...
    @overload
    def map(self, inputs: Iterable[Document], *, instructions: str, **kw) -> list[str]: ...


class Extract(Protocol):
    @overload
    def __call__(self, inputs: Document | Iterable[Source], output: type[V], **kw) -> list[V]: ...
    @overload
    def __call__(
        self, inputs: Document | Iterable[Source], *, instructions: str, **kw
    ) -> list[str]: ...
    @overload
    def map(self, inputs: Iterable[Document], output: type[V], **kw) -> list[list[V]]: ...
    @overload
    def map(self, inputs: Iterable[Document], *, instructions: str, **kw) -> list[list[str]]: ...


class Prompt(Protocol):
    @overload
    def __call__(
        self, prompt: str, result_type: TypeForm[V], *, context: object = ..., **kw
    ) -> V: ...
    @overload
    def __call__(
        self, prompt: str, result_type: type[str] = ..., *, context: object = ..., **kw
    ) -> str: ...
    @overload
    def map(
        self, prompt: str, result_type: TypeForm[V], *, context: Iterable[object], **kw
    ) -> list[V]: ...
    @overload
    def map(
        self, prompt: str, result_type: type[str] = ..., *, context: Iterable[object], **kw
    ) -> list[str]: ...


class Generate(Protocol):
    @overload
    def __call__(self, target: type[V], n: int = ..., instructions: str = ..., **kw) -> list[V]: ...
    @overload
    def __call__(self, *, n: int = ..., instructions: str, **kw) -> list[str]: ...
    @overload
    def map(
        self,
        target: type[V],
        n: int = ...,
        instructions: str = ...,
        *,
        context: Iterable[object],
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self, *, n: int = ..., instructions: str, context: Iterable[object], **kw
    ) -> list[list[str]]: ...


class _Decide(Protocol[Subjects, Questions, Answer, Nullable, Details]):
    @overload
    def __call__(
        self,
        inputs: Questions,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> Answer: ...
    @overload
    def __call__(
        self,
        inputs: Questions,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> Nullable: ...
    @overload
    def __call__(
        self, inputs: Questions, *, details: Literal[True], on_error: ErrorMode = ..., **kw
    ) -> Details: ...
    @overload
    def __call__(
        self,
        inputs: Subjects,
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> Answer: ...
    @overload
    def __call__(
        self,
        inputs: Subjects,
        question: str,
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> Nullable: ...
    @overload
    def __call__(
        self,
        inputs: Subjects,
        question: str,
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Details: ...


class Decide(_Decide[Evidence, DecisionInput, bool, bool | None, Decision[bool]], Protocol):
    map: _Decide[
        Iterable[Evidence],
        Iterable[DecisionInput],
        list[bool],
        list[bool | None],
        list[Decision[bool]],
    ]


class Classify(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> V: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> V | None: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[False] = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        nullable: Literal[True],
        **kw,
    ) -> list[V | None]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        choices: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[V]]: ...


class Label(Protocol):
    @overload
    def __call__(
        self,
        inputs: Evidence,
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[V]: ...
    @overload
    def __call__(
        self,
        inputs: Evidence,
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Decision[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Choices[V],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> list[list[V]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Evidence],
        labels: Choices[V],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> list[Decision[list[V]]]: ...


class _Score(Protocol[Subjects, Answer, Details]):
    @overload
    def __call__(
        self,
        inputs: Subjects,
        levels: Sequence[str],
        *,
        details: Literal[False] = ...,
        on_error: RaiseOnly = ...,
        **kw,
    ) -> Answer: ...
    @overload
    def __call__(
        self,
        inputs: Subjects,
        levels: Sequence[str],
        *,
        details: Literal[True],
        on_error: ErrorMode = ...,
        **kw,
    ) -> Details: ...


class Score(_Score[Evidence, float, Decision[float]], Protocol):
    map: _Score[Iterable[Evidence], list[float], list[Decision[float]]]


Candidate = TypeVar("Candidate", str, Passage)


class Locate(Protocol):
    @overload
    def __call__(self, inputs: Image, description: str, **kw) -> Box: ...
    @overload
    def __call__(
        self, inputs: Document | Iterable[Source], description: str, **kw
    ) -> list[Citation]: ...
    @overload
    def map(self, inputs: Iterable[Image], description: str, **kw) -> list[Box]: ...
    @overload
    def map(self, inputs: Iterable[Document], description: str, **kw) -> list[list[Citation]]: ...


class Rerank(Protocol):
    @overload
    def __call__(
        self, inputs: Iterable[Candidate], *, query: str, details: Literal[False] = ..., **kw
    ) -> list[Candidate]: ...
    @overload
    def __call__(
        self, inputs: Iterable[Candidate], *, query: str, details: Literal[True], **kw
    ) -> list[Ranked[Candidate]]: ...
    @overload
    def map(
        self,
        inputs: Iterable[Iterable[Candidate]],
        *,
        query: str,
        details: Literal[False] = ...,
        **kw,
    ) -> list[list[Candidate]]: ...
    @overload
    def map(
        self, inputs: Iterable[Iterable[Candidate]], *, query: str, details: Literal[True], **kw
    ) -> list[list[Ranked[Candidate]]]: ...


class EstimateQuantity(Protocol):
    def __call__(
        self, inputs: Document, question: str, *, bounds: tuple[float, float], **kw
    ) -> Estimate: ...
    def map(
        self, inputs: Iterable[Document], question: str, *, bounds: tuple[float, float], **kw
    ) -> list[Estimate]: ...


class Segment(Protocol):
    def __call__(self, image: Image, description: str, **kw) -> list[Mask]: ...
    def map(self, image: Iterable[Image], description: str, **kw) -> list[list[Mask]]: ...


class TrackObjects(Protocol):
    def __call__(self, frames: Iterable[Image], description: str, **kw) -> list[Track]: ...
    def map(
        self, frames: Iterable[Iterable[Image]], description: str, **kw
    ) -> list[list[Track]]: ...
