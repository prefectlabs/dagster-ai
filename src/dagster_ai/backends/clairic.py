"""Translate single, flat facts records and interval predictions to Workers AI."""

import os

from ..types import ConfigurationError, InvalidResponse, Unresolved
from .remote import Remote, answer, send


def properties(schema):
    item = schema["properties"]["records"]["items"]
    return schema["$defs"][item["$ref"].split("/")[-1]]["properties"]


def field_type(prop):
    return next(
        (p["type"] for p in prop.get("anyOf", [prop]) if p.get("type") != "null" and "type" in p),
        None,
    )


class Clairic(Remote):
    capabilities = frozenset({"fields", "estimate"})

    def schema_error(self, schema):
        if any(
            field_type(p) not in ("string", "number", "integer")
            for p in properties(schema).values()
        ):
            return "requires a flat record of text or numeric fields"
        return None

    def check(self):
        for env in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
            if not os.getenv(env):
                raise ConfigurationError(f"{self.revision}: set {env} on the worker")

    def reservation(self, request, size):
        # The provider can bill the entire input again for each text field.
        passes = len(properties(request.schema)) if request.operation == "fields" else 1
        return passes * (size + request.max_tokens)

    async def run(self, request):
        from pydantic_ai.providers.cloudflare import CloudflareProvider

        specs = {}
        if request.operation == "estimate":
            low, high = request.state["bounds"]
            specs["prediction"] = {
                "type": "estimate",
                "instructions": request.question,
                "min": low,
                "max": high,
            }
        else:
            for key, prop in properties(request.schema).items():
                kind = field_type(prop)
                specs[key] = {
                    "type": "text" if kind == "string" else "number",
                    "instructions": f"{key}. {prop.get('description', '')}\n{request.question}".strip(),
                }
                if kind == "integer":
                    specs[key]["decimals"] = 0
        body = {"model": "clairic", "state": request.state["text"], "fields": specs}
        async with CloudflareProvider() as cf:
            data = await send(
                cf.client,
                cf.base_url + "/ai/run/@cf/cloudflare/clairic",
                cf.api_key,
                request.timeout,
                body,
            )
        if data.get("success") is not True:
            raise InvalidResponse("Workers AI rejected request")
        result = data["result"]
        answers = result["answers"]
        if result.get("truncated") or answers.keys() != specs.keys():
            raise InvalidResponse("incomplete Clairic result")
        row = {}
        for key, spec in specs.items():
            item = answers[key]
            if (
                item["type"] != spec["type"]
                or not item.get("valid", True)
                or not item.get("complete", True)
            ):
                raise InvalidResponse("incomplete Clairic field")
            if request.operation == "estimate":
                if item["value"] is None:
                    raise Unresolved("no estimate")
                return answer(request, result, {k: item[k] for k in ("p10", "median", "p90")})
            value = item["value"]
            prop = properties(request.schema)[key]
            if value is None and "anyOf" not in prop:
                raise Unresolved("missing required field")
            if field_type(prop) == "integer" and isinstance(value, float) and value.is_integer():
                value = int(value)
            row[key] = value
        return answer(request, result, [row])
