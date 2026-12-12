# Research recovery and scheduling

## Working in the GUI

Enable Web and choose a depth. Follow-up messages continue the active objective. Check **New objective** before sending to start a separate investigation while preserving the transcript. This excludes earlier messages, snapshots and work items from the next model context. Settings and the live page cache still belong to the chat. The checkbox resets after sending.

**Saved observations** appears after a turn that returned research material. Expand a row to see its local ID, observation time, destination when available, locator and the text returned to the model. The panel displays untrusted text literally. A link in the answer opens the current site, which can change. Use the saved text to check an earlier version.

An incomplete turn with observations offers **Prepare follow-up**. This fills an empty composer without sending anything. Review the prompt before sending. It continues the *currently active* objective and starts a new turn with a new budget. It cannot resume an in-flight provider stream or switch back across a New objective boundary.

## Work and evidence

| Handle | Meaning | Local retrieval |
| --- | --- | --- |
| `W1`, `W2`, … | Work item in the active objective, allocated in replay order | `inspect(ref="W1")` |
| `S` plus 16 hex digits | Immutable observation keyed to one local action, including a worker read | `inspect(ref="S…")` |
| Search snapshot and rank | Discovery lead in a ranked result set | Inspect the search snapshot and follow the destination to verify it |

`inspect` uses no network. It costs one tool slot. Start with `ref="index"` and use the returned character cursor for subsequent pages. Snapshot hashes distinguish the observed text from the whole extracted document when available. An observation can be a window, a find result or a list of leads. Only observed output is retained. Another fetch can acquire a different version after eviction or expiry. The observation timestamp records when the harness obtained the view, which can come from cache or a recording.

The ledger replays successful writes and worker reports, including assignment failures that need attention. The following tool arguments illustrate a branch and its qualification. Replace example snapshot IDs with real observed IDs.

```json
{"item":"Effective period","qualifier":"current policy","priority":"high","status":"in_progress","next_step":"Check exceptions"}
{"item":"W1","finding":"The general rule gives 30 days","support":"S0123456789abcdef","quote":"30 days","evidence":"supported"}
{"item":"W1","finding":"An amendment gives the subgroup 14 days","opposes":"Sfedcba9876543210","status":"done"}
```

- Work status and evidence disposition are independent. The final example closes the work while leaving a dispute visible. Reopen with `status="todo"`. Capture a blocker, reopening condition in `reopen`, and next action in `next_step`.
- Use `alias` for another name and `qualifier` to separate homonyms. Use `merge_from` on the surviving item to copy findings and close the old item. Its ID stays inspectable. Use `split_from` on a new item to link it to the original and reopen the parent. The model must decide which evidence applies to the new branch.
- `support` and `opposes` require a saved page observation. A supplied `quote` must be a contiguous substring of the support text. The free-text `source` field is descriptive. The harness resolves standalone bracketed snapshot IDs in the final answer to links and flags missing or lead-only references. It cannot establish entailment, verify every free-form URL or identify all missing citations.
- Notes use an 8,000-character preview. Disputes and high-priority items sort first. Long findings remain available through inspection. After ordinary tool shortening, history projection removes older whole tool batches above a 320,000-character target, including their arguments and reasoning. User messages, standalone answers and the latest batch are protected. This is a character heuristic. Very large protected inputs can still overflow a provider window.

## Progress, completion and interruption

Research depth reports tool usage, distinct document hashes and unresolved items after each batch. Counts measure acquisition and recorded work. They cannot measure the completeness of an open-ended search.

Research, or Normal with at least three items, can withhold one proposed answer for a coverage review if the current turn used tools and open or disputed work remains. The model may seek more evidence or give a qualified answer. The review never requires universal closure. Direct answers without tool work skip it.

Delegation dispatches and child tool actions count toward the same hard ceiling. A wave reserves at least one action or 10% of the ceiling rounded down, whichever is greater, for the parent. Workers split the rest equally up to 20 actions each. The parent can still spend its reserve on checks. Tools switch off at the ceiling. If a model request cap is configured, workers share it and the final request remains available to the parent. These controls do not cap billed tokens or guarantee a provider response.

A worker wave waits at most 180 seconds by default. Interrupted jobs conservatively consume their allocated allowance. A blocked transport can finish later. Stop prevents subsequent work at cooperative boundaries. Late provider usage can be unknown.

The GUI stores snapshot events as they arrive in the same local JSONL file as the chat. These files and eval exports contain source text and may contain private information. On reload the store skips duplicate message IDs, retains unambiguous completed siblings, and labels missing tracked results interrupted. The model receives valid tool pairs. Abrupt shutdown can still lose buffered text or an uncommitted event. If synthesis fails after research, the harness can display a deterministic partial summary of notes, observations and recent failures. It keeps the incomplete outcome.

## Scripted scheduling comparison, 2026-12-12

Run `uv run pytest -s tests/test_delegate.py -k matched_read_schedules`. This exercises the actual loop with scripted completions and two synthetic 40 ms page reads. All modes have a ceiling of seven actions and six model requests. There is no paid inference.

| Mode | Observations recovered | Model requests | Tool actions | Peak reads | One local run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial parent | 2/2 | 2 | 2 | 1 | 91.9 ms |
| Parallel parent | 2/2 | 2 | 2 | 2 | 49.0 ms |
| Two workers | 2/2 | 6 | 4 | 2 | 51.2 ms |

The test asserts source text, call counts and overlap. Timing is illustrative. The scripted parent already knows both URLs and gives a canned answer. This measures scheduling and evidence retention only. It cannot establish answer quality, live latency or a benefit from independent reasoning. Ordinary reads stay serial by default. Set `parallel_reads=True` on `ChatSession` or `evals.run_task` to overlap batches consisting solely of page reads and page searches. Use `delegates=False` for single-researcher evals.

Before changing defaults, compare repeated live runs on independent and interacting branches with the same recorded corpus, action and request ceilings. Score supported claims, omitted obligations, cross-branch attribution errors, repeated acquisitions, tokens and elapsed time. Include a separate fixed-time comparison with real provider latency.
