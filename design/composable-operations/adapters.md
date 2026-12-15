# Model adapters

An operation describes what a caller gets. A model ID selects an implementation for the requested work. For instance, `typesafe:jev-1.14.0` uses Pydantic AI for a Boolean question and the TypeSafe SDK for a box in an image.

## Adding an implementation

1. Reuse the existing Pydantic AI interfaces for generation, decisions and embeddings. For a different request or result, implement a [specialized adapter](../../docs/providers/custom.mdx) with a minimal set of capabilities.
2. Register project engines in `AI.adapters()`. Pydantic AI provides model profiles for language and decision models. Dedicated integrations such as OCR use [specialized adapters](../../src/dagster_ai/models/__init__.py). Keep credential checks and network calls out of model discovery. Declare `external = True` on remote adapters.
3. Keep provider restrictions in the adapter. For example, Clairic's `schema_error` explains why it cannot fill a nested record. Automatic selection can move on to a compatible candidate. A user who explicitly chose Clairic gets the reason.
4. Run through the shared runtime. Validate the provider response before caching it and reconstruct source-aware values on every read. Keep provider-specific IDs and credentials out of user-facing operation signatures.
5. Exercise both [selection](../../tests/test_ordered_models.py) and [execution](../../tests/test_specialists.py), including an invalid reply, a protected input, a cache hit and a missing dependency. Use a mocked transport to test remote requests.

## Documenting specialized models

Keep required capabilities and the default choice in the operation guide’s **Configuration and compatible models** section. When an alternative model changes the behavior of the same operation, link from there to **Specialized models** at the end of the guide. Explain when to choose it, how to select it and what changes for the caller. For example, [Extract](../../docs/modeling/fields.mdx#specialized-models) covers relationships and events, while [Rank](../../docs/functions/rank.mdx#specialized-models) compares scoring methods. Keep shared credentials and installation steps in [Provider setup](../../docs/providers/specialists.mdx).

## Provider references

The [specialized model guide](../../docs/providers/specialists.mdx) lists supported IDs, credentials and links to provider documentation. The [Pydantic AI decision protocol](https://pydantic.dev/docs/ai/models/decision/) covers the existing choice, Boolean and scoring work. [Decider](https://docs.perplexity.ai/docs/decisions/decisions) adds source spans, while [Clairic](https://developers.cloudflare.com/workers-ai/models/clairic/) provides field and quantile responses.

[GLiNER2](https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/6-relation_extraction.md) and [CalOn](https://github.com/extraordinarylab/calon) have separate optional adapters in `dagster_ai.models.gliner2` and `dagster_ai.models.calon`. Both implement [typed extraction](../../src/dagster_ai/models/extraction.py). Keep both ends of a relation or all roles in an event together. Independently extracted lists cannot safely be joined by row position. GLiNER2 opts into batching with `batch_key`, `batch_limit` and `combine`. CalOn uses the default single-document path.
