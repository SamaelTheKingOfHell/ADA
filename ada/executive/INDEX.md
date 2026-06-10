# Folder Index: ada/executive

The prefrontal cortex (MIND.md §F): deliberative System-2 reasoning over the frozen
primitives. Reasoning *strategies* are data — teachable at runtime, zero retraining.

| File | Description |
|---|---|
| `deliberator.py` | `Deliberator` + steppable `Deliberation`: decompose → recall → solve → draft → critique → assemble. Pause/inspect/correct any step (manual thinking mode); edits flow into later steps. |
| `critic.py` | The mechanical symbol-grounding critic: every exact symbol (multi-digit number, dotted/snake/camel identifier) in a draft must appear in a source; ungrounded → stricter re-draft → forced honest abstain. Deterministic, cannot hallucinate. |
| `strategy.py` | `Strategy` (ordered ops + selection examples) + `StrategyRegistry` (semantic select, lexical fallback, runtime `add`). |
| `strategies/` | Ways of thinking as JSON data: `fato`, `calculo`, `investigar`. |
