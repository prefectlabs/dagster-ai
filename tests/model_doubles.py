"""Tiny synthetic replays, deliberately unsuitable as general predictors."""

import math
import re
from dataclasses import replace

from dagster_ai.adapters import Adapter, DecisionAdapter, Embedder, Generator
from dagster_ai.types import Reply, digest


class OfflineModels(Generator, Embedder):
    """Pydantic AI's local test models exercise the regular provider path."""

    capabilities = Generator.capabilities | Embedder.capabilities

    def invoke(self, request):
        from dagster_ai.providers import invoke

        if request.operation == "embed":
            return Reply(key=request.key, value=[1.0] * 8, tokens=1)
        return invoke("test", request)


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


class Text(Generator):
    """A few inspectable input patterns for the introductory examples."""

    def invoke(self, request):
        text = request.state.get("text", request.question.splitlines()[-1])
        if not request.schema:
            # The prompt tutorial uses the first sentence as a subject line.
            return Reply(key=request.key, value=text.partition(". ")[0].rstrip("."), tokens=0)
        properties = next(t for t in request.schema["$defs"].values() if "properties" in t)[
            "properties"
        ]
        rows = []
        if "dc_evidence" in properties:
            if "email" in request.question.lower():
                matches = re.findall(r"[\w.+-]+@[\w.-]+\.[a-z]+", text)
            else:
                pattern = (
                    r"\$\d+(?:\.\d+)?"
                    if "monetary" in request.question.lower()
                    else r"\d+(?:\.\d+)?"
                )
                matches = re.findall(pattern, text)
            for quote in matches:
                field = next(k for k in properties if k != "dc_evidence")
                raw = quote.removeprefix("$")
                convert = {"number": float, "integer": int, "string": str}[
                    properties[field]["type"]
                ]
                rows.append({field: convert(raw), "dc_evidence": quote})
        elif request.question.startswith("Transform") and "Summarize the text" in request.question:
            title = text.split(". ")[0].rstrip(".") + "."
            if "short issue title" in request.question and "charged twice" in text:
                title = "Duplicate charge"
            rows = [{"value": title}]
        elif "subject" in properties:
            rows = [{"subject": text.partition(". ")[0].rstrip(".")}]
        elif properties.get("value", {}).get("type") == "array":
            numbers = {"one": 1, "two": 2, "three": 3, "four": 4}
            words = re.findall(r"\w+", text.lower())
            if words and all(word in numbers for word in words):
                rows = [{"value": [numbers[word] for word in words]}]
        elif text == "NYC":
            place = {"city": "New York", "state": "New York"}
            rows = [place if "city" in properties else {"value": "New York, New York"}]
        elif text == "three hundred dollars":
            rows = [{"value": 300}]
        return Reply(key=request.key, value=rows, tokens=0)


class Examples(Generator):
    """Replay the generated examples in the guides."""

    def invoke(self, request):
        examples = (
            "Can I change my billing address?",
            "Where can I find your security report?",
            "Do you offer annual pricing?",
        )
        size = request.schema["properties"]["records"]["minItems"]
        fields = next(iter(request.schema["$defs"].values()))["properties"]
        if set(fields) == {"name", "country"}:
            cities = [
                ("Lisbon", "Portugal"),
                ("Kraków", "Poland"),
                ("Tromsø", "Norway"),
                ("Accra", "Ghana"),
                ("Montevideo", "Uruguay"),
            ]
            return Reply(
                key=request.key,
                value=[dict(name=name, country=country) for name, country in cities[:size]],
                tokens=0,
            )
        if "European cities" in request.question:
            examples = ("Lisbon", "Kraków", "Tromsø")
        elif "US cities" in request.question:
            examples = (
                "Billings, MT",
                "Burlington, VT",
                "Fresno, CA",
                "Marfa, TX",
                "Nashville, TN",
                "Duluth, MN",
            )
        elif "Feature requests for a calendar app" in request.question:
            examples = (
                "Show two time zones side by side.",
                "Let guests vote on a meeting time.",
                "Block travel time between events.",
            )
        elif "World capitals" in request.question:
            examples = ("Accra", "Ljubljana", "Montevideo")
        elif "Apple products" in request.question:
            examples = ("Apple II", "iPod", "Apple Watch")
        elif "detective novel" in request.question:
            examples = ("Nell Mercer", "Felix Osei", "Iris Bell")
        elif "Requests to show two time zones" in request.question:
            examples = (
                "I work in Lisbon with a team in Tokyo. Can I see both clocks next to my meetings?",
                "Please show the time back home when I'm traveling.",
                "I want to see both my clients' hours and mine in week view.",
            )
        elif "Fictional cars" in request.question:
            cars = [
                dict(make="Morrow", model="Finch", year=2020, msrp_usd=18900),
                dict(make="Northline", model="Summit", year=2024, msrp_usd=42500),
                dict(make="Vela", model="Meridian", year=2026, msrp_usd=81000),
            ]
            return Reply(key=request.key, value=cars, tokens=0)
        key = "question" if "question" in fields else "value"
        return Reply(key=request.key, value=[{key: value} for value in examples[:size]], tokens=0)


class Decisions(DecisionAdapter):
    capabilities = DecisionAdapter.capabilities | {"score"}

    def invoke(self, request):
        state = request.state
        text = str(state.get("task", state.get("text", state))).lower()
        evidence = str(state.get("evidence", text)).lower()
        if request.operation == "score":
            idx = len(request.options) - 1 if "outage" in text else 0
            return Reply(
                key=request.key,
                value=float(idx),
                tokens=0,
                confidence=1.0,
                probabilities={str(i): float(i == idx) for i in range(len(request.options))},
            )
        if request.operation == "decide":
            value = (
                0.98
                if "faulty" in self.revision
                or re.search(r"i[’']ll\b", evidence)
                or evidence.strip() in {"yes", "true"}
                else (0.5 if "unsure" in evidence else 0.02)
            )
        elif request.operation == "label":
            value = {
                k: 0.98 if k.lower() in text or (k == "deadline" and "friday" in text) else 0.02
                for k in request.options
            }
        elif "Billing" in request.options and "charged twice" in text:
            value = "Billing"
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
        elif {"positive", "negative"}.issubset(request.options) and "excellent" in text:
            value = "positive"
        elif {"positive", "negative"}.issubset(request.options) and "terrible" in text:
            value = "negative"
        else:
            value = next((k for k in request.options if k.lower() in text), "other")
        if request.operation == "classify" and value in request.options:
            split = (
                "unsure" in text and self.revision == "decisions-v1" and len(request.options) > 1
            )
            p = 1 / len(request.options) if split else 0.0
            return Reply(
                key=request.key,
                value=value,
                tokens=0,
                confidence=0.0 if split else 1.0,
                probabilities={k: p if split else float(k == value) for k in request.options},
            )
        return Reply(key=request.key, value=value, tokens=0)


class PrivateSpans(DecisionAdapter):
    """Recognize only the invented person and address from the tutorial."""

    capabilities = frozenset({"detect"})

    def invoke(self, request):
        spans = [
            [match.start(), match.end(), kind]
            for literal, kind in (("Pat Lee", "PERSON"), ("87 Example Way", "ADDRESS"))
            for match in re.finditer(re.escape(literal), request.state["text"])
        ]
        return Reply(key=request.key, value=spans, tokens=0)


class Discounts(DecisionAdapter):
    """Synthetic decisions for just the negotiated discount example."""

    capabilities = frozenset({"decide"})

    def invoke(self, request):
        text = request.state["text"].lower()
        if "discount" not in request.question.lower():
            return Reply(key=request.key, value=None, tokens=0)
        p = 0.99 if "negotiated" in text and "%" in text else 0.5 if "discount" in text else 0.02
        return Reply(key=request.key, value=p, tokens=0)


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
        if "texts" in request.state:
            values = [
                self.invoke(replace(request, state={"text": text})).value
                for text in request.state["texts"]
            ]
            return Reply(key=request.key, value=values, tokens=0)
        words = set(re.findall(r"\w+", request.state["text"].lower()))
        concepts = (
            {"billing", "invoice", "invoices"},
            {"pricing", "price", "cost"},
            {"security", "audit"},
            {"past", "history", "migration"},
        )
        values = [float(bool(words & group)) for group in concepts]
        return Reply(key=request.key, value=values, tokens=0)


class Specialists(Adapter):
    """Offline examples. The locator uses literal matches and the ranker counts shared words."""

    capabilities = frozenset({"locate", "estimate", "rank", "parse", "box", "segment", "track"})

    def invoke(self, request):
        q = request.question
        state = request.state
        mask = {"width": 1280, "height": 720, "runs": [[0, 48620]]}
        value: object
        if request.operation == "locate":
            value = [
                {"start": m.start(), "end": m.end(), "text": m.group()}
                for m in re.finditer(re.escape(q), state["text"], re.IGNORECASE)
            ]
        elif request.operation == "rank":
            words = set(q.lower().split())
            scored = [
                {"score": float(len(words.intersection(s.lower().split()))), "index": i}
                for i, s in enumerate(state["documents"])
            ]
            value = sorted(scored, key=lambda r: -r["score"])[: state["k"]]
        elif request.operation == "parse":
            value = [{"index": 0, "markdown": "Payment terms: Net 30."}]
        elif request.operation == "estimate":
            value = {"p10": 21.0, "median": 30.0, "p90": 38.0}
        elif request.operation == "box":
            value = {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 1.0}
        elif request.operation == "segment":
            value = [mask]
        else:
            value = [{"id": 1, "frames": [mask for _ in state["frames"]]}]
        return Reply(key=request.key, value=value, tokens=0)


def fixtures():
    return {"test": OfflineModels("test")} | {
        "fixture:" + name: cls(name, 0.0)
        for cls, names in (
            (Specialists, ["specialists-v1"]),
            (PrivateSpans, ["pii-v1"]),
            (Discounts, ["discounts-v1"]),
            (Tasks, ["tasks-v1"]),
            (Text, ["text-v1"]),
            (Examples, ["examples-v1"]),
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


def example_reply(name, request):
    """Stub the provider boundary for runnable guides and sample pipelines."""
    if request.operation == "embed":
        return TicketEmbedder(name).invoke(request)
    if request.operation == "generate":
        if "candidates" in request.state:
            indices = [1, 0]
            return Reply(key=request.key, value=[{"index": i} for i in indices], tokens=0)
        if "evidence" in str(request.schema) and "owner" in str(request.schema):
            return Tasks(name).invoke(request)
        if request.schema.get("properties", {}).get("records", {}).get("minItems", 0) > 1:
            return Examples(name).invoke(request)
        return Text(name).invoke(request)
    if request.operation == "score" and request.state.get("text") == "Fast and easy!":
        return Reply(
            key=request.key,
            value=3.5,
            probabilities={"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.5, "4": 0.5},
            confidence=0.95,
            tokens=0,
        )
    if request.operation == "classify":
        # Keep illustrative predictions in the test provider so examples can use natural inputs.
        predictions = {
            "Works, but setup took hours.": ("neutral", 0.6),
            "It keeps crashing.": ("negative", 0.8),
            "Fast and easy!": ("positive", 0.95),
            "I was charged twice.": ("billing", 0.95),
            "AWS EMEA": ("Amazon Web Services", 0.95),
            "DELTA 0062341 ATLANTA": ("Delta Air Lines", 0.9),
            "DELTA": ("Delta Air Lines", 0.6),
            "JOES PIZZA NYC": ("None of these", 0.95),
            "I upgraded yesterday but my account still says Free.": (
                ("billing", 0.6) if name.startswith("openai:") else ("support", 0.95)
            ),
        }
        prediction = predictions.get(request.state.get("text"))
        if prediction and "None of these" in request.options:
            # The match can be in another group of a long list.
            choice, confidence = prediction
            prediction = (choice if choice in request.options else "None of these", confidence)
        if prediction and prediction[0] in request.options:
            choice, confidence = prediction
            return Reply(key=request.key, value=choice, confidence=confidence, tokens=0)
    revision = "decisions-v1" if name.startswith("openai:") else name
    if "even as a suggestion" in request.question:
        revision = "faulty-v1"
    reply = Decisions(revision).invoke(request)
    if request.operation == "classify" and reply.confidence == 0.0:
        return reply.model_copy(update={"confidence": 0.6, "probabilities": None})
    return reply


if __name__ == "__main__":
    import os
    import runpy
    import sys
    from pathlib import Path

    from pydantic_ai import models

    from dagster_ai import providers

    providers.invoke = example_reply
    os.environ["OPENAI_API_KEY"] = "offline"
    sys.argv.pop(0)
    with models.override_allow_model_requests(False):
        if sys.argv[0] == "-m":
            sys.argv.pop(0)
            runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
        else:
            sys.path.insert(0, str(Path(sys.argv[0]).parent))
            runpy.run_path(sys.argv[0], run_name="__main__")
