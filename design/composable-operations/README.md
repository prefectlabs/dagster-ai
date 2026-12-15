# Composable operations

Keep one vocabulary on the client, on `AI.asset` and in `dagster_ai.ops`. Re-export the common operations at the package root. Group the [operation guides](../../docs/functions/overview.mdx) by what users want to do with their data. Use ordinary Python values to connect operations and Dagster assets to decide where results should persist.

When multiple models can produce the same result, keep one operation and explain how the methods differ. For example, `rank` can use a joint comparison, an independent score per item or a search ranker. All three return the original objects in order. When the result requires a dedicated implementation, put the operation under **Specialized operations** and name the supported models in its guide, docstring and configuration error. Document any automatic selection, such as the default embedding model. Require an explicit choice for operations without a default.

## When does a new operation earn its name?

1. **What changes downstream?** A user can highlight a location, join a classification to a table or pass ranked candidates straight to a context builder. That difference should survive a provider change.
2. **Can an existing operation express it?** Try a different target type, instruction, choice set or model. A separate verb is worthwhile when callers would otherwise rebuild the same validation, ordering, cardinality or identity rules.
3. **Can we specify the behavior independently of a vendor?** Write the signature, empty result, batch behavior, failure case and one consumer. A single implementation can be enough if those rules make sense on their own.

| Proposed task | Implementation | Why |
| --- | --- | --- |
| Extract a field | `cast` | One target value per input. A scalar or a record describes the output. |
| Extract a relation or event | `extract` | One row per match. Its schema keeps the entities and their roles together. |
| Compute a due date | `cast` followed by date arithmetic | Once the date and terms are known, ordinary code can apply the rule exactly. |
| Estimate a quantity | `cast` for one value, `estimate` for a prediction interval | Only the interval requires a provider that returns ordered quantiles. |
| Forecast a series | `forecast` | An ordered history yields exactly one value per future period. |
| Locate an object or extract a span | `locate` | The input determines the coordinate system. Validate text offsets against the exact source or check normalized image coordinates. |
| Order candidates | `rank` | Preserve item identity across native ranking, structured generation and independent scoring. |
| Parse a PDF | `parse` | Preserve page order and layout alongside a reusable text source. |
| Segment objects | `segment` | Pixel masks describe the foreground of each object. |
| Track objects | `track` | An object's identity and frame positions survive periods when it disappears. |

## Model selection

For each step, prefer a field override, then a call override, an operation default, a role default and finally the first compatible entry in `models`. The list order resolves ties. With no routing or access settings, select the default provider by API key. A configured model list always takes precedence over the environment.

The [routing example](routing.py) exercises the public client. Set `CLASSIFIER_MODEL` and `FALLBACK_MODEL` to two different classifier IDs and configure credentials for both classifiers and the embedding model. See [adapter notes](adapters.md), [configuration](../../docs/operations/configuration.mdx) and the [batching guide](../../docs/modeling/collections.mdx).
