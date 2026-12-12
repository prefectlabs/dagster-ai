"""Tiny synthetic replays, deliberately unsuitable as general predictors."""

import math
import re

from .adapters import DecisionAdapter, Embedder, Generator
from .types import Reply, digest


class Tasks(Generator):
    def invoke(self, request):
        rows = []
        for raw in request.state["text"].splitlines():
            line = raw.strip()
            match = re.fullmatch(r"([\w -]+): (?:I[’']ll (.+)|Maybe (\w+) could (.+)\?)", line)
            if not match:
                continue
            speaker, promise, nominee, proposal = match.groups()
            task, _, due = (promise or proposal).rstrip(".").partition(" by ")
            rows.append(dict(owner=nominee or speaker, task=task, due=due or None, evidence=line))
        return Reply(key=request.key, value=rows, tokens=0)


class Decisions(DecisionAdapter):
    def invoke(self, request):
        state = request.state
        text = str(state.get("task", state.get("text", state))).lower()
        evidence = str(state.get("evidence", text)).lower()
        if request.operation == "decide":
            value = (
                0.98
                if "faulty" in self.revision or re.search(r"i[’']ll\b", evidence)
                else (0.5 if "unsure" in evidence else 0.02)
            )
        elif request.operation == "label":
            value = {
                k: 0.98 if k.lower() in text or (k == "deadline" and "friday" in text) else 0.02
                for k in request.options
            }
        elif "completed" in request.options:
            matches = set()
            for message in state.get("context", []):
                body = message["text"].lower()
                if body.startswith(state["owner"].lower() + ":") and any(
                    w in body and w in text for w in ("security", "pricing", "migration")
                ):
                    if "sent" in body:
                        matches.add("completed")
                    if "withdraw" in body:
                        matches.add("withdrawn")
            value = "uncertain" if len(matches) > 1 else next(iter(matches), "open")
        elif "promise" in request.options:
            value = (
                "promise"
                if re.search(r"i[’']ll\b", text)
                else ("request" if "?" in text else "other")
            )
        else:
            value = next((k for k in request.options if k.lower() in text), "other")
        return Reply(key=request.key, value=value, tokens=0)


class Router(Decisions):
    capabilities = frozenset({"classify"})


class HashEmbedder(Embedder):
    def invoke(self, request):
        counts = [0] * 256
        for word in re.findall(r"\w+", request.state["text"].lower()):
            counts[int(digest(word)[:2], 16)] += 1
        norm = math.sqrt(sum(x * x for x in counts)) or 1
        return Reply(key=request.key, value=[x / norm for x in counts], tokens=0)


class TicketEmbedder(Embedder):
    """Four hand-coded features make the tiny search example inspectable."""

    def invoke(self, request):
        words = set(re.findall(r"\w+", request.state["text"].lower()))
        concepts = (
            {"billing", "invoice", "invoices"},
            {"pricing", "price", "cost"},
            {"security", "audit"},
            {"past", "history"},
        )
        values = [float(bool(words & group)) for group in concepts]
        return Reply(key=request.key, value=values, tokens=0)


def fixtures():
    return {
        "fixture:" + name: cls(name, 0.0)
        for cls, names in (
            (Tasks, ["tasks-v1"]),
            (
                Decisions,
                [
                    "decisions-v1",
                    "jev-acceptance-v1",
                    "faulty-v1",
                    "corrected-v2",
                    "jev-topics-v2",
                    "resolution-v1",
                ],
            ),
            (Router, ["local-routing-v3", "local-routing-v4"]),
            (HashEmbedder, ["hash-v1"]),
            (TicketEmbedder, ["tickets-v1"]),
        )
        for name in names
    }
