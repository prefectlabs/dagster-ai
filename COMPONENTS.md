# Build AI assets with Dagster Components

![Dagster shows a redaction asset feeding separate label and embedding assets, then a DuckDB search index.](docs/images/components.png)

Configure a [Dagster AI Component](docs/dagster/catalog.mdx) in a **Dagster+ location with editing enabled**, check in a `defs.yaml` file or instantiate the same class in Python. The project supplies the `AI` resource, access policy and storage. Every Component produces one asset with native lineage and model usage metadata. [Python assets](docs/dagster/assets.mdx) support the full set of [operations](docs/functions/overview.mdx).

[Run the local walkthrough](docs/recipes/component-search.mdx) · [Browse Component settings](docs/dagster/component-settings.mdx) · [Troubleshoot a missing Component](docs/reference/troubleshooting.mdx#the-component-is-missing)

## Example pipeline

Run these commands from the repository root. Set `OPENAI_API_KEY` for the synthetic ticket examples, including embeddings.

```bash
uv sync --locked --all-packages --no-editable
source example/catalog.sh
uv run --no-editable python -m customer_intelligence.catalog
uv run --no-editable python -m customer_intelligence.catalog --search "past invoices"
uv run --no-editable dagster dev -m customer_intelligence.catalog -h 127.0.0.1 -p 3141
```

The search returns `Where can I see my billing history? [EMAIL]`. Open [Lineage](http://127.0.0.1:3141/asset-groups) and filter for `+key:"search_index"`. Redact masks private details before the cleaned ticket is stored. Label and Embed can run independently. A Python asset joins the two results in DuckDB. Search compares a new query vector against those stored vectors.

The [example code location](example/src/customer_intelligence/catalog.py) loads the [YAML files](example/src/customer_intelligence/ai_defs), registers an in-memory source for the synthetic inbox and stores the other assets through the Dagster I/O manager. The local instance, cache and index live under `example/.state-catalog/home`. To start fresh, stop that server and move `example/.state-catalog` to an unused backup name. Source the shell script again to create a new directory.

## Choose the input and output

| Component | Input | Result |
| --- | --- | --- |
| [Cast](docs/dagster/component-settings.mdx#cast) | Text column | Scalar, list or named record in one column |
| [Classify](docs/dagster/component-settings.mdx#classify) | Text column | One category with optional confidence |
| [Decide](docs/dagster/component-settings.mdx#decide) | Text column | Boolean with optional null and probability of yes |
| [Embed](docs/dagster/component-settings.mdx#embed) | Text column | Numeric vector and optional model space ID |
| [Extract](docs/dagster/component-settings.mdx#extract) | Versioned sources | Zero or more typed records per source |
| [Sample](docs/dagster/component-settings.mdx#sample) | Description, count and optional variation | A new synthetic dataset |
| [Label](docs/dagster/component-settings.mdx#label) | Text column | Zero or more labels per row |
| [Prompt](docs/dagster/component-settings.mdx#prompt) | Text column | One answer per row to a custom instruction |
| [Redact](docs/dagster/component-settings.mdx#redact) | Text column | Clean text and explicitly retained fields |
| [Score](docs/dagster/component-settings.mdx#score) | Text column | Numeric rating with optional confidence |
| [Summarize](docs/dagster/component-settings.mdx#summarize) | Text column | One short summary per row |

## Project configuration

Install Dagster AI in the code location. Register the [AI resource](docs/dagster/assets.mdx#resources) and use a Component tree to load definitions. Run `dg list components` in that environment. For example, to add a vector column to an existing `tickets` asset, scaffold an Embed definition.

```bash
dg scaffold defs dagster_ai.EmbedComponent searchable_tickets
dg check defs
```

Inspect the resulting file and adjust the input key and column for your data. Column inputs are lists of dictionaries. The resource’s `embedding_model` supplies the default model. The same resource can supply `decision_model` for topic labels and `llm` for summaries. Keep credentials on the worker. Select approved record types and account partitions by name in the [project registry](example/src/customer_intelligence/dagster_ai_registry.py).

## How to verify the editor integration

The [integration test](tests/components/test_editor.py) writes the catalog definitions through Dagster’s app-managed state storage, reopens them, materializes the catalog and changes the topic list. It checks that only the topic and index assets run after the change. Tests also cover rejected import paths, scaffold parity and form schemas on Dagster 1.13.33.

The local open source UI shows lineage, asset events and usage. A hosted Dagster+ editor still needs a visual check. Use a private test location with only the sample inputs and resources. Load the components from saved editor state or YAML once per key to avoid duplicate definitions.

1. Confirm that the Component types in the catalog appear and that the author has edit access.
2. Create Embed with input `tickets`, text column `question`, output `searchable_tickets` and vector space column `space`.
3. Save and reopen the definition. Check the defaults, advanced settings and resource binding.
4. Materialize it. Confirm two rows, a consistent vector width and two embedding calls on a fresh cache. A repeat should show two hits and zero model calls.
5. Edit a Label definition and check that it survives a code location reload. Confirm a read-only viewer cannot save edits.

## Design notes

Each operation has its own form so a person adding an embedding column sees only the settings that apply to embeddings. Both Python and Component assets call the same AI methods. That keeps retries, costs, model policy and [decision routing](docs/modeling/routing.mdx) consistent.

Eric Thomas’s [component library](https://github.com/eric-thomas-dagster/dagster-component-templates) already covers many of these workflows. His [embedding component](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/assets/ai/embeddings_generator/component.py#L605) and [prompt executor](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/assets/ai/llm_prompt_executor/component.py#L529) opt into editor forms and wire upstream values through Dagster asset inputs. We follow the [field conventions](https://github.com/eric-thomas-dagster/dagster-component-templates/blob/6dcc991824525dc8b7d7bc33e2ab6d6164d19a20/FIELD_CONVENTIONS.md) for upstream keys and columns. We kept `asset_key` for the output so existing extraction files continue to load.
