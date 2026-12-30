"""Local text redaction. Keep matched values out of the audit record."""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar

from .adapters import DecisionAdapter
from .plan import Job, Step
from .routing import choose
from .types import (
    BudgetExceeded,
    ConfigurationError,
    ContextError,
    InvalidResponse,
    Reply,
    Request,
    Source,
    digest,
    exceeds,
)

if TYPE_CHECKING:
    from .client import AI


class SensitiveDataError(ContextError):
    """A protected request or result still contains a recognized pattern."""


# Keep number boundaries out of hashes, identifiers, and longer digit sequences.
_EMAIL = re.compile(
    r"(?<![\w.+%'-])[\w.!#$%&'*+/=?^_`{|}~-]{1,128}@"
    r"(?:[\w-]+\.)+[\w-]{2,}(?![\w-])",
    re.IGNORECASE,
)
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}"
    r"|\+\d(?:[ ().-]{0,3}\d){7,14})"
    r"(?![.-]?\d)(?:[ ]*(?:ext\.?|x)[ ]*\d{1,8})?(?!\w)",
    re.IGNORECASE,
)
_SSN = re.compile(r"(?<!\w)\d{3}([- ])\d{2}\1\d{4}(?!\w)")
_CARD = re.compile(r"(?<!\w)\d(?:[ -]?\d){12,18}(?!\w)")
_SECRET_NAME = (
    r"(?:password|passwd|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|client[_ -]?secret)"
)
_SECRET_KEY = re.compile(_SECRET_NAME, re.IGNORECASE)
_SECRET = re.compile(
    rf"""(?<!\w)(?:bearer[ \t]+[\w.~+/=-]+|["']?{_SECRET_NAME}["']?[ \t]*[:=][ \t]*"""
    r"""(?:"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|[^\s,;&"'<>]+))""",
    re.IGNORECASE,
)


def _card(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdecimal()]
    return (
        len(set(digits)) > 1
        and sum(
            (d * 2 - 9 if d > 4 else d * 2) if i % 2 else d for i, d in enumerate(reversed(digits))
        )
        % 10
        == 0
    )


class Redactor:
    """Rules are compiled per operation. Caller-supplied values are literal strings."""

    def __init__(self, terms: Iterable[str] = ()):
        if isinstance(terms, str):
            raise ConfigurationError("supply a collection of sensitive terms")
        self.rules = [
            ("SECRET", _SECRET),
            ("EMAIL", _EMAIL),
            ("CARD", _CARD),
            ("SSN", _SSN),
            ("PHONE", _PHONE),
        ]
        for term in terms:
            if not isinstance(term, str) or not term.strip():
                raise ConfigurationError("sensitive terms must be nonempty strings")
            # Look ahead so repeated terms can overlap, as in "ababa" with "aba".
            literal = re.compile(f"(?=({re.escape(term)}))", re.IGNORECASE)
            self.rules.append(("PRIVATE", literal))

    def _spans(self, text: str):
        for kind, pattern in self.rules:
            for match in pattern.finditer(text):
                if kind != "CARD" or _card(match[0]):
                    start, end = match.span(1 if kind == "PRIVATE" else 0)
                    yield start, end, kind

    def check(self, value: object) -> None:
        """Reject a match without including its contents in exceptions or logs."""
        if isinstance(value, str):
            if next(self._spans(value), None) is not None:
                raise SensitiveDataError("sensitive data detected, redact before continuing")
        elif isinstance(value, int) and not isinstance(value, bool):
            self.check(str(value))
        elif isinstance(value, Mapping):
            for key, child in value.items():
                if (
                    isinstance(key, str)
                    and _SECRET_KEY.fullmatch(key)
                    and child not in (None, "", "[SECRET]")
                ):
                    raise SensitiveDataError("omit credential fields from model inputs")
                self.check(key)
                self.check(child)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self.check(item)

    def preview(self, item: str | Source, counts: Counter[str]) -> str:
        if isinstance(item, Source):
            self.check((item.id, item.account, item.version))
            text = item.text
        else:
            text = item
        return rewrite(text, self._spans(text), counts)


Span = tuple[int, int, str]


def rewrite(text: str, matches: Iterable[Span], counts: Counter[str]) -> str:
    # Merge overlapping detections, so even a shorter literal inside a secret
    # cannot leave a suffix exposed. Adjacent matches stay separate.
    spans: list[tuple[int, int, str]] = []
    for start, end, kind in sorted(matches, key=lambda span: (span[0], -span[1])):
        if spans and start < spans[-1][1]:
            left, right, previous = spans[-1]
            spans[-1] = (left, max(end, right), previous)
        else:
            spans.append((start, end, kind))
    if not spans:
        return text
    out: list[str] = []
    cursor = 0
    for start, end, kind in spans:
        counts[kind] += 1
        out.extend((text[cursor:start], f"[{kind}]"))
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def derived(item: str | Source, text: str) -> str | Source:
    # Anchor citations to the final output, never to an intermediate preview.
    if isinstance(item, str):
        return text
    if text == item.text:
        return item
    version = "redacted-" + digest([item.version, text])
    return item.model_copy(update={"text": text, "version": version})


Text = TypeVar("Text", str, Source)
_KINDS = {
    "private_person": "PERSON",
    "private_address": "ADDRESS",
    "private_email": "EMAIL",
    "private_phone": "PHONE",
    "private_url": "URL",
    "private_date": "DATE",
    "account_number": "ACCOUNT",
    "secret": "SECRET",
}
_ALLOWED = frozenset(_KINDS.values()) | {"SSN", "CARD", "PRIVATE"}


@dataclass(frozen=True, kw_only=True)
class SpanDetector(DecisionAdapter):
    """Bind a local function returning (start, exclusive end, category) for each match."""

    capabilities = frozenset({"detect"})
    estimated_cost: float | None = 0
    detect: Callable[[str], Iterable[Span]] = field(repr=False, compare=False)

    def invoke(self, request: Request) -> Reply:
        spans = [list(match) for match in self.detect(request.state["text"])]
        return Reply(key=request.key, value=spans, output_tokens=0)


@dataclass(frozen=True, kw_only=True)
class PrivacyFilter(DecisionAdapter):
    """Bind a local, preconfigured opf.OPF engine. Never persist OPF's text or placeholders."""

    capabilities = frozenset({"detect"})
    estimated_cost: float | None = 0
    engine: Any = field(repr=False, compare=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def invoke(self, request: Request) -> Reply:
        text = request.state["text"]
        # OPF lazily initializes a shared inference runtime.
        with self._lock:
            result = self.engine.redact(text)
        if result.warning or result.text != text:
            raise InvalidResponse("privacy detector changed the input")
        spans = []
        for span in result.detected_spans:
            if span.label not in _KINDS or text[span.start : span.end] != span.text:
                raise InvalidResponse("invalid privacy detector output")
            spans.append([span.start, span.end, _KINDS[span.label]])
        return Reply(key=request.key, value=spans, output_tokens=0)


class RedactionStep(Step):
    """Only offsets, fixed category names, and probabilities may enter storage."""

    def check_reply(self, reply: Reply, text: str) -> None:
        if reply.revision or reply.probabilities is not None:
            raise InvalidResponse("unexpected redaction metadata")
        if self.operation == "decide":
            # The normal Boolean interpreter validates the probability.
            return
        if type(reply.value) is not list:
            raise InvalidResponse("expected a list of sensitive spans")
        for span in reply.value:
            if not (
                type(span) is list
                and len(span) == 3
                and type(span[0]) is int
                and type(span[1]) is int
                and 0 <= span[0] < span[1] <= len(text)
                and type(span[2]) is str
                and span[2] in _ALLOWED
            ):
                raise InvalidResponse("invalid sensitive span")


def review(
    ai: "AI",
    rows: list[str | Source],
    previews: list[str],
    counts: Counter[str],
    *,
    detector: str | None,
    question: str | None,
    model: str | None,
    threshold: float | None,
) -> list[str]:
    """Collect all local decisions, then apply only validated edits to the original previews."""
    if question is None and (model is not None or threshold is not None):
        raise ConfigurationError("a line decision requires a redaction question")
    if question is not None and (not isinstance(question, str) or not question.strip()):
        raise ConfigurationError("redaction question required")
    if threshold is not None and (
        type(threshold) not in (float, int) or not ai.threshold <= threshold <= 1
    ):
        raise ConfigurationError("threshold must tighten the Boolean cutoff")
    if detector is None and question is None:
        return previews

    jobs: list[tuple[RedactionStep, dict[str, str], int, int, int]] = []

    def schedule(step: RedactionStep, row: int, start: int, end: int) -> None:
        state = {"text": previews[row][start:end]}
        jobs.append((step, state, row, start, end))

    if detector is not None:
        step = RedactionStep("redact.spans", "detect", detector, ("text",), "")
        for i, text in enumerate(previews):
            if text.strip():
                schedule(step, i, 0, len(text))
    if question is not None:
        step = RedactionStep(
            "redact.line",
            "decide",
            choose(ai, "redact", model, capability="decide")[0],
            ("text",),
            question,
        )
        lines = 0
        for i, text in enumerate(previews):
            offset = 0
            for line in text.splitlines(keepends=True):
                if line.strip():
                    lines += 1
                    if exceeds(lines, ai.max_rows):
                        raise BudgetExceeded("redaction line limit")
                    end = offset + len(line.splitlines()[0])
                    schedule(step, i, offset, end)
                offset += len(line)

    if not jobs:
        return previews

    fingerprints = [digest(preview) for preview in previews]

    def identity(step: RedactionStep, row: int, start: int) -> list[str | int]:
        item = rows[row]
        source = [item.account, item.id, item.version] if isinstance(item, Source) else [ai.account]
        return [*source, step.field, start, fingerprints[row]]

    results = ai.runtime.run(
        (Job(step, state, identity(step, row, start)) for step, state, row, start, _ in jobs),
        threshold=threshold,
        details=True,
    )
    edits: list[list[Span]] = [[] for _ in previews]
    for (step, _, row, start, end), result in zip(jobs, results, strict=True):
        if step.operation == "detect":
            edits[row].extend((a, b, kind) for a, b, kind in result.value)
        elif result.value is not False:
            # Mask both positive answers and abstentions. No model can undo a previous match.
            edits[row].append((start, end, "PRIVATE"))
    return [rewrite(text, spans, counts) for text, spans in zip(previews, edits, strict=True)]
