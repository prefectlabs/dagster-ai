"""Local text redaction. Keep matched values out of the audit record."""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TypeVar

from .types import ConfigurationError, ContextError, Source, digest


class SensitiveDataError(ContextError):
    """A protected request or result still contains a recognized pattern."""


# Keep number boundaries out of hashes, identifiers and longer digit sequences.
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

    def mask(self, text: str, counts: Counter[str]) -> str:
        # Merge overlapping detections, so even a shorter literal inside a secret
        # cannot leave a suffix exposed. Adjacent matches stay separate.
        spans: list[tuple[int, int, str]] = []
        for start, end, kind in sorted(self._spans(text), key=lambda span: (span[0], -span[1])):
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

    def clean(self, item: str | Source, counts: Counter[str]) -> str | Source:
        if isinstance(item, str):
            return self.mask(item, counts)
        # Never rewrite an account or a business key. A changed body is a new
        # derived version, so citations cannot silently refer to the original.
        self.check((item.id, item.account, item.version))
        text = self.mask(item.text, counts)
        if text == item.text:
            return item
        version = "redacted-" + digest([item.version, text])
        return item.model_copy(update={"text": text, "version": version})


Text = TypeVar("Text", str, Source)
