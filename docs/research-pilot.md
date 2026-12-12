# Research harness pilot, 2026-12-12

**Keep the existing soft-limit nudge and provider-default effort.** All ten runs finished and matched all 15 expected region, code and source associations. No run added unexpected regions or missed a recording. These two cases reached a ceiling on accuracy. One observation per cell gives little evidence about latency, effort or when to stop a longer investigation.

## Design

[The pilot](../src/llm/evals/pilot.py) uses a frozen synthetic archive. The simple index gives one final code. The branching index links to two bulletins that supersede its provisional codes. One bulletin repeats a withdrawn code. Scoring requires an exact JSON association and a successful fetch of the corresponding fixture text. Excess work counts tool calls above the number of required pages.

Every variant ran on both cases, in reverse order for the branching case. The first three rows vary stopping policy alone. Compare the fourth to the first for effort and the fifth to the first for model defaults. Default effort means the request omitted the setting. The provider's actual default may coincide with high.

The soft target was one call where enabled, with a hard limit of three, no delegates, four model rounds maximum, 2,048 output tokens per request, a 60-second client timeout and SDK retries disabled. Only synthetic data went to Moonshot. Web retrieval was offline. Repeating `uv run python -m llm.evals.pilot --live` incurs new model charges and writes a new local JSONL file.

## Observations

Each cell reports **tool calls / total reported tokens / wall seconds**. Pro denotes `kimi-k3.1-pro`. K3 denotes `kimi-k3`.

| Model, effort, stopping policy | Simple | Branching |
| --- | ---: | ---: |
| Pro, default, current | 1 / 2,676 / 12.4 | 3 / 4,410 / 16.7 |
| Pro, default, neutral review | 1 / 3,169 / 28.1 | 3 / 4,631 / 17.5 |
| Pro, default, hard limit only | 1 / 2,749 / 16.8 | 3 / 4,125 / 12.0 |
| Pro, high, current | 1 / 2,558 / 7.6 | 3 / 4,476 / 14.1 |
| K3, default, current | 2 / 8,120 / 53.1 | 3 / 4,631 / 14.0 |

There were 26 model requests and 21 tool calls. The only excess call was K3 searching the cached simple page after fetching it. Each Pro simple run took two model requests. Every other run took three. All branching runs fetched the index and then both bulletins together. The returned model identifiers matched the requests. No monetary cost estimate was collected.

Local run file `pilot-f8d849171cb94b22872cca319f865ecb.jsonl` records code hash prefix `34744d1e`. The pilot preceded final trace identifier, retry feedback and request projection refinements. It measures that recorded build. No retrieval failures occurred.

## Limits and next comparison

The branching case used the entire allowance just to read the necessary pages. It tests premature stopping at the soft target but leaves no opportunity for excess exploration after both reads. The prompt also explicitly asks for the bulletins. It supplies no evidence on discovering branches independently or reconciling long histories. The single extra K3 action cannot establish a model ranking.

For a larger experiment, give the model spare budget after the last necessary read. Include plausible distractors, inaccessible branches and late corrections. Predeclare an acceptable omission rate, repeat paired trials with randomized order, and compare supported associations and calls after sufficient evidence separately for each difficulty level. Test effort on identical evidence packets as well as end to end to distinguish synthesis from retrieval behavior.
