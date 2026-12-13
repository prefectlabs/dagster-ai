# AI operations in the Dagster component editor

**Proposal for the Dagster team** · Dagster AI currently ships `ExtractComponent` for Python and YAML. The forms and component names below describe the next release we want to build.

## The first five minutes

An analyst has a table of support tickets and wants to make it searchable. In the Dagster UI, they select **Redact**, choose the ticket body and save a cleaned asset. They select **Embed**, choose the cleaned column and save a table with an embedding beside each question. They add **Label** on a separate branch to make topics available as filters.

The analyst can change the topic list next week without rebuilding the embeddings. The team operating the pipeline can see exactly which model ran, what it cost when a price is known, and which rows need review. A platform engineer sets up the shared AI resource and storage once.

**Start with Embed.** Adding a vector column to an existing table exercises asset selection, column mapping, resource access, persistence, model identity and usage reporting in one small form. Redact and Label complete the first context pipeline.

## The first form

| What the author sees | Example | What Dagster saves |
| --- | --- | --- |
| Output asset | `searchable_tickets` | `asset_key`, also the component ID source |
| Upstream asset | `redacted_tickets` | `upstream_asset_key`, a real data dependency |
| Text column | `question` | `input_column` |
| Embedding column | `embedding` | `output_column`, defaulted |
| Advanced → AI resource | `ai` | `resource_key`, defaulted |

The proposed YAML for the same configuration is small enough to review alongside the asset definition.

```yaml
type: dagster_ai.EmbedComponent
attributes:
  asset_key: searchable_tickets
  upstream_asset_key: redacted_tickets
  input_column: question
  output_column: embedding
  resource_key: ai
```

Keep each operation discoverable by name in the picker. A single generic “AI” form would ask a user building a vector column to navigate settings for classification, extraction and generation. Each component should expose only its own choices.

## What we can reuse

Eric Thomas’s [component library](https://github.com/eric-thomas-dagster/dagster-component-templates) already covers many of these workflows. His [embedding component](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/assets/ai/embeddings_generator/component.py#L605) and [prompt executor](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/assets/ai/llm_prompt_executor/component.py#L529) opt into editor forms and wire upstream values through Dagster asset inputs. Adopt the [field conventions](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/FIELD_CONVENTIONS.md) for upstream keys and columns. Keep `asset_key` for our output to preserve existing extraction definitions.

Our contribution is a shared runtime for all the forms. Each component calls the corresponding `AI` operation, so provider support, model permissions, privacy checks, retries, caching, budgets, decision routing and usage reporting stay consistent with Python assets. The operator configures credentials in the deployment. A form can select an approved resource or model override. It cannot authorize external access.

**Verified locally on Dagster 1.13.33.** The existing extraction class has no form configuration. A temporary Embed schema using [`ComponentFormConfig`](https://github.com/dagster-io/dagster/blob/master/python_modules/dagster/dagster/components/resolved/form_config.py) with `label="Embed"` and `editable=True` emitted `x-app-managed`. Dagster’s `split_form_schema` preserved the required fields, ID source, column default and advanced resource control. This verifies the schema path only. Confirm the target deployment discovers third-party types and can load the project’s AI resource before building out the catalog.

## Delivery sequence

| PR | Deliverable | Acceptance test |
| --- | --- | --- |
| 1 | **Embed** and the shared asset builder | Install from a wheel. Create, save, reopen and materialize a component in the target editor. Compare its schema and rows with Python and YAML. Search a persisted DuckDB vector column from a fresh process. |
| 2 | **Redact** and **Label** | Redact before persistence. Fork the clean table into topic and embedding assets. Edit labels and rerun that branch. Confirm the stored vectors stay unchanged. |
| 3 | **Decide**, **Classify** and **Score** | Expose a question, single-choice vocabulary or ordered rubric. Route uncertain results to review. Exercise an approved fallback and prove that all paths use zero generations. |
| 4 | **Summarize**, **Cast**, **Prompt** and **Generate** | Test one result per row, list-valued columns, typed prompts and a synthetic source with an exact row count. Show generated rows separately from source-backed findings. |
| 5 | **Extract** and **Enrich** | Preserve the old extraction YAML. Allow an unpartitioned input. Resolve an approved schema by name, verify evidence and keep inherited fields unchanged. Use decision models for nested judgments. |

Each PR includes a scaffold, an editable example, the Python equivalent, a screenshot of the saved definition and tests against the installed wheel. Defer retrieval and packing until the editor has a clear way to express a query, candidate collection, source permissions and a context budget together.

## Shared behavior

- **Data.** Start with ordered rows of named columns and the project’s I/O manager. Convert a table to the selected column once. Preserve row keys, ordering and nulls. Reject missing columns, unexpected types and output collisions. A redaction asset replaces the sensitive text or projects only approved columns. Never copy the raw input into a public preview.
- **Shape.** Label produces a list per row. Classify selects one value. Decide and Classify can return null for review. Keep confidence separate from the result when the provider supplies it. Embed stores numeric arrays and records the embedding space and dimension. Reject a query built in a different space. Extract can expand one source to many rows, each tied to its source version.
- **Model policy.** Offer the resource defaults first. Limit overrides to approved IDs. For typed results, expose a project-owned schema registry. Keep arbitrary Python imports, secret values and executable expressions out of editor fields. Pass prompt data as context and keep instructions separate.
- **Dagster.** Build one asset per component. Use `AssetIn` for loaded data and declare the resource dependency. Support unpartitioned inputs first. Propagate compatible partitions and scope each account before inference. Avoid automatic retries at both the job and model layers.
- **Visibility.** Set kinds `AI` and the operation on every generated asset, including local redaction. Keep storage kinds such as `duckdb` where appropriate. Dagster rejects `✨ AI` as a kind key. Use the sparkle in the display layer. For ordinary Python assets, offer an opt-in definitions transform based on declared AI resource dependencies. Runtime-only calls can provide usage metadata but cannot reliably set a static graph badge.
- **Failure.** Validate form inputs and bindings before requesting a model. Fail the materialization on invalid or partial output. Keep the last approved asset available. Emit the same `ai/` counters and private provenance references as Python, without duplicating charges or exposing raw prompts.

## Release checks

1. Test the installed package with `dg list components`, `dg scaffold defs` and `dg check defs`. Snapshot the editor’s data and UI schemas and round-trip saved configuration. Keep a fixture for the existing extraction YAML.
2. Materialize equivalent Python, YAML and editor-authored definitions. Compare asset keys, input values, lineage, kinds, partitions, checks, record shapes, usage and cache behavior. Use offline models for every automated test.
3. Run a denied-model case, a wrong-sized generation, an uncertain classification, a cross-account request and a redaction failure. Verify the output table and event metadata cannot expose sensitive rows.
4. Record the actual UI flow in a private test deployment. Verify edit and reload behavior, permissions and the presence of the shared resource. Start with text fields for asset and column names until the editor’s selectors are confirmed.
