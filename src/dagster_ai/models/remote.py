"""Native requests for operations outside Pydantic AI's model interfaces."""

import asyncio
import os

import httpx2
from genai_prices import Usage
from pydantic_ai import exceptions, models

from ..adapters import ListedAdapter
from ..pricing import price
from ..types import ConfigurationError, InvalidResponse, Reply, TransientError


class Remote(ListedAdapter):
    key_env = ""
    endpoint = ""

    def check(self):
        if self.key_env and not os.getenv(self.key_env):
            raise ConfigurationError(f"{self.revision}: set {self.key_env} on the worker")

    def invoke(self, request):
        models.check_allow_model_requests()
        try:
            reply = asyncio.run(self.run(request))
            if reply.input_tokens is None:
                return reply
            usage = Usage(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
            return reply.model_copy(update={"cost": price(self.model_id, usage, reply.revision)})
        except (TimeoutError, httpx2.TransportError):
            raise TransientError("temporary provider failure") from None
        except (KeyError, AttributeError, TypeError, ValueError):
            raise InvalidResponse("malformed provider response") from None
        except exceptions.UserError:
            raise ConfigurationError(f"check credentials for {self.revision}") from None

    async def run(self, request):
        raise NotImplementedError

    async def post(self, request, body):
        async with httpx2.AsyncClient() as client:
            return await send(
                client, self.endpoint, os.environ[self.key_env], request.timeout, body
            )


async def send(client, endpoint, key, timeout, body):
    response = await client.post(
        endpoint, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=timeout
    )
    if response.status_code in (408, 429) or response.status_code >= 500:
        raise TransientError(f"temporary provider error ({response.status_code})")
    if response.status_code in (401, 403):
        raise ConfigurationError("provider denied access. Check the worker credentials")
    if not response.is_success:
        raise InvalidResponse(f"provider rejected request ({response.status_code})")
    return response.json()


def answer(request, result, value):
    usage = result.get("usage", {})
    return Reply(
        key=request.key,
        value=value,
        revision=result.get("model", ""),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
    )


class Decider(Remote):
    capabilities = frozenset({"locate"})
    key_env = "PERPLEXITY_API_KEY"
    endpoint = "https://api.perplexity.ai/v1/decisions"

    async def run(self, request):
        result = await self.post(
            request,
            {
                "model": self.revision.split(":", 1)[1],
                "state": request.state["text"],
                "questions": {"q": {"type": "locate", "instructions": request.question}},
            },
        )
        hit = result["answers"]["q"]
        if hit["type"] != "locate" or result.get("truncated") or not isinstance(hit["spans"], list):
            raise InvalidResponse("expected complete locate results")
        return answer(
            request,
            result,
            [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in hit["spans"]],
        )


class Cohere(Remote):
    capabilities = frozenset({"rank"})
    key_env = "COHERE_API_KEY"
    endpoint = "https://api.cohere.com/v2/rerank"

    async def run(self, request):
        result = await self.post(
            request,
            {
                "model": self.revision.split(":", 1)[1],
                "query": request.question,
                "documents": request.state["documents"],
                "top_n": request.state["k"],
            },
        )
        if not isinstance(result["results"], list):
            raise InvalidResponse("expected ranked documents")
        # Cohere bills reranking by input tokens alone.
        billed = result.get("meta", {}).get("billed_units", {}).get("input_tokens")
        if billed is not None:
            result["usage"] = {"input_tokens": billed, "output_tokens": 0}
        return answer(
            request,
            result,
            [{"index": r["index"], "score": r["relevance_score"]} for r in result["results"]],
        )


class Mistral(Remote):
    capabilities = frozenset({"parse"})
    key_env = "MISTRAL_API_KEY"
    endpoint = "https://api.mistral.ai/v1/ocr"

    async def run(self, request):
        url = "data:application/pdf;base64," + request.state["pdf"]
        result = await self.post(
            request,
            {
                "model": self.revision.split(":", 1)[1],
                "document": {"type": "document_url", "document_url": url},
                "include_blocks": True,
            },
        )
        pages = result["pages"]
        if not isinstance(pages, list) or result.get("usage_info", {}).get(
            "pages_processed", len(pages)
        ) != len(pages):
            raise InvalidResponse("incomplete OCR result")
        reply = answer(
            request,
            result,
            [
                {"index": p["index"], "markdown": p["markdown"], "blocks": p.get("blocks") or []}
                for p in pages
            ],
        )
        cost = price(self.model_id, Usage(input_document_pages=len(pages)), reply.revision)
        return reply.model_copy(update={"cost": cost})
