# Decision log · December 12, 2026

| Decision | Reason and tradeoff |
|---|---|
| Use an independent uv workspace and pin Dagster 1.13.33. | A downstream wheel and a local path dependency exercise ordinary public Dagster integration. Other versions remain untested. |
| Compile the facts schema first. | Remove bounded fields before dispatch. Reject unsupported shapes and incompatible routes. Trusted adapter authors remain responsible for implementing the advertised capability honestly. |
| Separate acceptance, resolution and queue policy. | A message refresh costs two status decisions for Acme. Bounded account context is easy to inspect but grows with every message. Narrow by task and time for larger accounts. |
| Store typed JSON versions in DuckDB and private responses in SQLite. | The demo survives process restarts with no services. Local locks and a single operator suit a laptop. Shared writers require a durable queue, a consistent input snapshot and transactional version checks. |
| Keep serving approval independent from materialization. | A failed upstream check can leave staged data behind. The reader compares the active fingerprint, approved row and successful producing run. Rebuild upstream when missing. |
| Use version-local record IDs. | Corrected or deleted tasks disappear from current manifests. Reliable cross-version identity needs an upstream business key. Avoid guessing from similar text. |
| Use an in-process agent adapter and an independent lexical index. | Read, refresh and poll are testable without opening a network endpoint. A worker crash can strand a refresh handle. No outbound action is defined. |
| Keep the example’s synthetic reference table visible. | It makes the acceptance error understandable in native Dagster. Replace it with access-controlled samples and opaque event metadata for real data. |
| Serve the original MDX with Mintlify dev. | The preview uses the installed renderer. It stays local with usage telemetry disabled. Local search requires authentication. |
| Delegate model access to Pydantic AI. | Model IDs work with the provider dependencies and credentials for their role. The Decisions API preserves Noul probabilities and keyed choices. The worker checks the model class before dispatch. Tests exercise Pydantic AI clients with simulated network responses. |
| Introduce one Dagster asset inside a real three-asset pipeline. | The welcome page shows the graph, labeling function and resulting rows. The two-asset quickstart runs in memory. Only the search recipe requires persistent storage. |
| Store the ticket embedding in a DuckDB array. | A small fixed vocabulary makes the numbers and example queries reproducible. Cosine search scans the table. Trained retrieval quality and a physical vector index remain separate evaluation tasks. |

## Before adoption

The 120-case matrix uses synthetic templates. Do not extrapolate accuracy, latency or price to a provider. Still needed are held-out human labels, calibration, independent generative comparison outside the package, a timed second-asset exercise and a partner workflow using existing storage. No live inference, external outreach, publication or production action has been authorized.

Native UI opportunities include a permission-aware jump from a record to its exact evidence span, a version comparison for changed field plans, and historical bands for cost and abstention. These are proposals only. No Dagster core files changed.
