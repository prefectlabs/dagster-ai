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
| Split support topics and embeddings into separate Dagster assets. | Both receive the same AI resource and cleaned messages. A topic change can reuse stored vectors. Rebuild both branches when the inbox changes. The two-asset quickstart runs in memory. |
| Make uncertainty opt-in for direct calls. | `nullable=True` preserves unresolved rows as `None` without weakening strict callers. Marvin’s `classify(text, bool, ...)` and `decide` share one decision request and cache entry. Invalid replies still fail. |
| Store the ticket embedding in a DuckDB array. | A small fixed vocabulary makes the numbers and example queries reproducible. Cosine search scans the table. Trained retrieval quality and a physical vector index remain separate evaluation tasks. |
| Carry forward Marvin’s result shapes. | One cast, many findings and original-object choices make downstream row counts and keys predictable. Preserve grouped empty results and keep evidence in the private manifest when the public type has no citation. |
| Route each operation to one of three defaults. | An explicit LLM handles open fields, a decision model handles closed judgments and rubric scores, and an embedder supplies vectors. No implicit spending or generative fallback. Shared instructions affect both requests and cache keys. |
| Accept a runtime instruction and a Python result type in `ai.prompt`. | The caller can build an instruction from current data and get a typed result without a decorator. Plain text uses native Pydantic AI text output. Structured results share the existing decision rules. A single prompt can require several model calls. |
| Keep confidence separate from probability. | A minimum confidence can hold back choices and scores. A Boolean uses probability of yes. Secondary decisions on uncertainty require opt-in. Thresholds require calibration. |
| Emit usage per Dagster output. | Collect dispatched attempts in the public operation, then merge counts in Dagster’s output metadata. Unknown usage stays unknown. Explicit attribution avoids double charging multi-assets. Private trace retrieval requires the same storage and scope. |
| Provide a small retrieval path. | Version checks, cosine ranking and byte-bounded JSON preserve evidence without a vector database. Large-scale search, reranking, access control and provider-specific token budgets belong to the deployment. Defer speech until an audio workflow needs it. |
| Redact at ingestion and count replacements by category. | Local patterns and private terms keep matched text out of the first stored asset. Changed sources get new citation coordinates. An opt-in guard rejects recognized values at the model boundary. Patterns can miss identifying details, so teams still need to review their own data. |
| Leave entity resolution and deduplication to the knowledge index. | The index can compare records across sources and manage identity over time. The transformation library preserves the source keys it receives. |
| Separate detection from rewriting. | Local rules run first. Optional local span detection and per-line decisions can only add edits. Python applies them without paraphrasing. An abstention masks the line, which can discard useful facts. Errors stop the batch. External adapters cannot receive the partially cleaned text. |
| Keep provider SDKs in the development group. | Applications install the Pydantic AI extras they need. A local detector can supply character offsets through `SpanDetector` without depending on a vendor. |

## Before adoption

The 120-case matrix uses synthetic templates. Do not extrapolate accuracy, latency or price to a provider. Still needed are held-out human labels, calibration, independent generative comparison outside the package, a timed second-asset exercise and a partner workflow using existing storage. No live inference, external outreach, publication or production action has been authorized.

Native UI opportunities include a permission-aware jump from a record to its exact evidence span, a version comparison for changed field plans, and historical bands for cost and abstention. These are proposals only. No Dagster core files changed.
