# MORTAL Rules

MORTAL stands for Measured, Observable, Readable, Traceable, Accurate, and Lean. This file is a binding review and repair standard for AI-generated Python, Jupyter notebooks, data science workflows, GPU workloads, and the scripts or modules they invoke.

Read it in full before changing code, and check the result against it before reporting a review complete. Never copy this document, its rule identifiers, or its wording into source comments, docstrings, runtime output, or notebook markdown. Compliance is proven by what the code does and what its execution shows, never by text claiming compliance.

## Contents

- [1. Authority, Scope, And Priority](#1-authority-scope-and-priority)
- [2. Definition Of A MORTAL Pass](#2-definition-of-a-mortal-pass)
- [3. The Six MORTAL Principles](#3-the-six-mortal-principles)
- [4. Non-Negotiable Anti-Slop Laws](#4-non-negotiable-anti-slop-laws)
- [5. AI Review Protocol](#5-ai-review-protocol)
- [6. Long Notebook Review Protocol](#6-long-notebook-review-protocol)
- [7. Severity Levels](#7-severity-levels)
- [8. Comments, Docstrings, And Explanatory Prose](#8-comments-docstrings-and-explanatory-prose)
- [9. Formatting And Line Wrapping](#9-formatting-and-line-wrapping)
- [10. Runtime Output, Logging, And Progress](#10-runtime-output-logging-and-progress)
- [11. Dynamic Values And Hard-Coded Claims](#11-dynamic-values-and-hard-coded-claims)
- [12. Python Structure And Maintainability](#12-python-structure-and-maintainability)
- [13. Jupyter Notebook Design](#13-jupyter-notebook-design)
- [14. External Modules, Subprocesses, Model Calls, And Background Work](#14-external-modules-subprocesses-model-calls-and-background-work)
- [15. Configuration, Environment, And Reproducibility](#15-configuration-environment-and-reproducibility)
- [16. Data Science And Research Quality](#16-data-science-and-research-quality)
- [17. Visualization And Notebook Display](#17-visualization-and-notebook-display)
- [18. Performance And NVIDIA GPU Workloads](#18-performance-and-nvidia-gpu-workloads)
- [19. Error Handling And Status Accuracy](#19-error-handling-and-status-accuracy)
- [20. Artifacts, Files, And Checkpoints](#20-artifacts-files-and-checkpoints)
- [21. Common AI Correctness Failures To Search For](#21-common-ai-correctness-failures-to-search-for)
- [22. Automated Heuristic Scan](#22-automated-heuristic-scan)
- [23. Reference Rewrites](#23-reference-rewrites)
- [24. Validation Checklist](#24-validation-checklist)
- [25. Required Final Review Report Format](#25-required-final-review-report-format)
- [26. Canonical AI Review Request](#26-canonical-ai-review-request)
- [27. Final Gate](#27-final-gate)

## 1. Authority, Scope, And Priority

### 1.1 Word Meanings

- **MUST:** required. A violation blocks a MORTAL pass and is a finding.
- **MUST NOT:** forbidden. Its presence is a finding.
- **SHOULD:** the default. Depart from it only when the code carries a specific stated reason.
- **MAY:** permitted. Choose it only when it adds measurable value.

### 1.2 Priority Order

1. Correctness and data integrity.
2. Dynamic truthfulness of every result and status.
3. Observable execution: three-phase reporting and visualization at every stage.
4. Reproducibility and traceability.
5. Performance and resource efficiency.
6. Readability and maintainability of the source.
7. Concision of the source.
8. Cosmetic polish.

Never sacrifice a higher priority to improve a lower one. Short code is not useful when it is wrong, and a tidy notebook is not useful when the run is invisible. Concision applies to source text: comments, docstrings, helpers, abstractions, and duplicated prose. It never applies to runtime reporting or visualization, which are the evidence the run produces.

### 1.3 How To Apply This File

- **Cite a rule identifier.** Every finding names one numbered identifier, such as `OUT-003` or `NB-021`. Section 1.4 maps every prefix to its subject. The six principles in section 3 are the ranking, not citation vocabulary.
- **Rate every finding.** Use `P0`, `P1`, `P2`, or `P3` exactly as defined in section 7. Fix every P0, P1, and P2.
- **Follow the protocol in sections 5 and 6.** When a harness already supplies the inventory, the ledger, the file map, or scanner signals, verify what it gives you and work from it rather than rebuilding it. Treat a signal as a place to look, never as a proven defect.
- **Repair in place.** Preserve behavior unless a correctness defect requires a change, and state any intentional behavior change in the finding.
- **Add what is missing.** A repair adds the before, during, and after reporting a stage lacks, and the figures it lacks, as readily as it removes redundant source.
- **Report only evidence.** An unexecuted check is unvalidated, not passed.

### 1.4 Rule Identifier Index

| Prefix | Subject |
| --- | --- |
| `GEN` | Anti-slop laws |
| `COM` | Comments |
| `DOC` | Docstrings |
| `PRO` | Prose placement |
| `FMT` | Formatting and wrapping |
| `OUT` | Runtime output |
| `PRG` | Progress |
| `LOG` | Logging |
| `DYN` | Dynamic values |
| `PY` | Python structure |
| `NB` | Notebook design |
| `MOD` | Imported project logic |
| `PROC` | Subprocesses |
| `LLM` | Model, agent, and inference calls |
| `TMO` | Timeouts and liveness |
| `BG` | Background work |
| `CFG` | Configuration |
| `ENV` | Environment |
| `REP` | Randomness and seeds |
| `TIME` | Timing |
| `CACHE` | Caches and resume |
| `DS` | Data science quality |
| `VIS` | Visualization |
| `PERF` | Performance |
| `GPU` | GPU workloads |
| `ERR` | Error handling |
| `ART` | Artifacts and checkpoints |

## 2. Definition Of A MORTAL Pass

Code passes only when all of the following are true:

- It executes through the intended path without relying on stale state.
- It reports current values computed from the active run, configuration, data, model, environment, and artifacts.
- It does not present configured, estimated, historical, cached, skipped, or planned values as measured results.
- Every code cell reports what it is about to do, what it is doing while it runs, and what it produced.
- Long-running work streams current metrics, process health, and failures while it runs, not after.
- Every stage displays a figure or a table of its input, its transform, or its result.
- Notebook-native results appear inline while the notebook runs.
- Core analysis and stage logic are visible and traceable.
- Comments and docstrings explain only information that the code cannot express clearly.
- Runtime output is dynamic, specific, and detailed enough to follow the run without reading the source.
- The code has no arbitrary mid-sentence wrapping caused by a fixed source width.
- Test mode exercises the same logic with smaller inputs instead of describing work that did not run.
- Errors fail the relevant stage and preserve the cause.
- Every model call is ledgered whole, with its prompt, its parameters, its raw response, its token accounting, and its finish reason.
- Every wait is bounded by a stall window and settled by a liveness probe, never by a guessed wall clock.
- Artifacts are versioned, attributable to the current run, and validated after writing.
- The final review includes execution or test evidence.
- The AI has inspected the entire target, not only the most recent or most visible portion.

A review is **BLOCKED**, not passed, when the required environment, data, model, hardware, credentials, or dependencies are unavailable. State the exact blocker and the checks that remain unexecuted.

## 3. The Six MORTAL Principles

These six principles explain why the numbered rules exist and how to break a tie between them. They are not citation vocabulary: a finding names a numbered rule identifier.

### M: Measured

- Runtime claims MUST come from runtime values.
- Estimated values MUST be labeled as estimates and show their inputs or formula.
- Configured thresholds MUST be labeled as configuration, not measurement.
- Historical values belong in documentation, issue history, or changelogs, not live status output.

### O: Observable

- Every code cell MUST announce the work before it starts, report the work while it runs, and report the result when it finishes.
- Reporting MUST name what is being processed: the file, table, model, device, item, or batch, with counts, running metrics, elapsed time, and the paths being written.
- Every stage MUST be visualized. Plot the input, the transform, and the result, and display each figure inline in the cell that creates it.
- The notebook MUST expose what long work is doing, how far it has progressed, what resources it is using, and where outputs are written.
- Background processes MUST have a visible handle, process identifier, status, log path, lifecycle, and cleanup path.

### R: Readable

- Code MUST be organized around clear operations and data flow.
- Comments MUST explain why, an invariant, or a non-obvious constraint.
- Human-language strings MUST NOT be split into fragments solely to satisfy an arbitrary line width.
- Notebook cells MUST be divided by conceptual work, not by a target number of lines.

### T: Traceable

- Every result MUST be attributable to code, configuration, data, model, environment, and run identity.
- Imported project logic MUST be discoverable by path and version.
- Caches and checkpoints MUST include enough identity to prevent stale reuse.

### A: Accurate

- Status labels MUST match reality.
- A skipped, planned, estimated, blocked, cached, or unmeasured stage MUST NOT be marked complete and measured.
- Errors MUST NOT be converted into success messages, empty results, or silent fallbacks.

### L: Lean

- Leanness applies to source text: comments, docstrings, helpers, abstractions, dead code, and duplicated prose. It never applies to runtime reporting or figures.
- Every comment, docstring, helper, abstraction, and file MUST justify its existence.
- Static explanation belongs in markdown or project documentation, never in a print.
- Runtime output MUST be structured and information-dense: many lines, each carrying current values, rather than paragraphs of prose.
- The review SHOULD cut redundant source while adding the reporting and visualization the run lacks.

## 4. Non-Negotiable Anti-Slop Laws

- **GEN-001** Read the full target and its active rule files before changing anything.
- **GEN-002** Repair the existing implementation in place unless a rewrite is explicitly requested or the current design is irrecoverably unsafe.
- **GEN-003** Do not add comments to explain code that should instead be simplified.
- **GEN-004** Do not duplicate the same explanation in markdown, a code comment, a docstring, and a print statement.
- **GEN-005** Do not add a helper, class, registry, wrapper, factory, or module for a single obvious operation.
- **GEN-006** Do not hide complexity by moving it into a new file without reducing or testing it.
- **GEN-007** Do not claim that code was tested unless the exact command or execution path ran and its result is available.
- **GEN-008** Do not leave placeholder branches, fake data, invented results, empty success objects, or messages that describe what would have happened.
- **GEN-009** Do not preserve a bad pattern merely because a formatter, linter, template, or prior AI introduced it.
- **GEN-010** Do not optimize for a fixed source width at the cost of human readability.
- **GEN-011** Do not perform broad style churn outside the reviewed scope.
- **GEN-012** Do not change public behavior silently. State and validate intentional semantic changes.
- **GEN-013** Do not add compliance comments such as `# MORTAL fix` or `# follows rule OUT-003`.
- **GEN-014** Do not praise the code during review. Report defects, changes, validation, and remaining blockers.
- **GEN-015** Delete redundant code and prose before adding new scaffolding.

## 5. AI Review Protocol

Work the passes in order. Do not begin by rewriting the first cells encountered. When a harness already supplies a pass 0 artifact such as an inventory, a file map, a ledger, or scanner signals, check it against the target and continue from it rather than rebuilding it.

### Pass 0: Build a Complete Inventory

Inspect every relevant file and every notebook cell. Record:

- File path, file type, size, and role.
- Notebook cell index and stable cell identifier.
- Heading and purpose of each stage.
- Imports and imported project modules.
- User-editable parameters and configuration sources.
- Functions, classes, global objects, and mutable state.
- Variables defined in one cell and consumed in another.
- Data sources, model sources, endpoints, and credentials.
- Subprocesses, threads, asynchronous tasks, telemetry, servers, and background workers.
- Artifacts read, written, overwritten, cached, or resumed.
- Plots created, displayed, saved, and closed.
- Tests, validators, assertions, gates, and stage-status transitions.
- Existing outputs and whether they match the current code and parameters.

Before editing, collect baseline counts:

- Code cells.
- Markdown cells and headings.
- Code lines.
- Comment lines.
- Docstring lines.
- `print` calls.
- Logging calls.
- Progress bars.
- Plot calls.
- `display` calls.
- Subprocess and background-process calls.
- Absolute paths.
- Hard-coded numeric claims in strings.
- Broad exception handlers.
- Warning suppressions.
- Cells with no output at all.
- Cells missing a before, during, or after report.
- Stages that change data with no figure of the input, the change, or the result.
- Variables with a leading underscore that are used in later cells.

Do not claim a full review without a complete inventory.

### Pass 1: Correctness and Dynamic Truth

Review for:

- Invented or outdated API calls.
- Incorrect argument names, return types, shapes, units, dtypes, devices, or file formats.
- Hard-coded runtime claims.
- Incorrect status transitions.
- Empty or placeholder results treated as success.
- Cached results reused under changed inputs.
- Test-mode branches that skip the real path.
- Errors caught and converted into continuation.
- Data leakage, invalid comparisons, and mismatched baselines.
- Missing validation after file writes or model operations.

Fix correctness before formatting.

### Pass 2: Notebook Semantics and Observability

Review for:

- Hidden work in imported modules, nested scripts, generated code, subprocesses, or background threads.
- Cells that depend on execution order not represented by the top-to-bottom flow.
- Cells that produce no output at all.
- Stages missing a before, during, or after report.
- Long operations with no changing progress.
- Status lines that repeat a fixed sentence instead of carrying current values.
- Stages that transform, filter, join, or score data with no figure of the input, the change, or the result.
- Plots saved but not displayed.
- Dataframes printed as text instead of displayed.
- Stale output from an older run.
- One operation split into many tiny heading and code pairs.
- Test mode that prints a description instead of running a small representative workload.

### Pass 3: Unslop the Source

Remove or rewrite:

- Redundant comments.
- Long notebook-helper docstrings.
- Mid-sentence string wrapping.
- Paragraph-length prints and exceptions, replaced by structured fields carrying the same facts.
- Status lines that state a fixed sentence with no current value in it.
- Historical stories embedded in code.
- Duplicate headings.
- Helpers used once without a real abstraction benefit.
- Manual alignment spaces.
- Unused imports and variables.
- Generic names and cross-cell temporary variables.
- Boilerplate that satisfies a style rule while adding nothing to the run.

This pass targets source text. It reduces comment lines, docstring lines, and duplicated prose; it does not reduce reporting or figures. Turning one paragraph-length print into several structured lines is a correct outcome of this pass.

### Pass 4: Performance and Resource Use

Review for:

- Repeated expensive computation.
- Unnecessary CPU to GPU or GPU to CPU transfers.
- Per-row Python loops that can be vectorized or batched.
- Unbounded in-memory logs or result accumulation.
- Incorrect timing around asynchronous GPU work.
- Excessive progress refresh and telemetry overhead.
- Resource leaks, orphan processes, open figures, files, sockets, and model servers.
- Cache keys that omit important inputs.
- GPU use that adds transfer overhead without accelerating the workload.
- Silent CPU fallback.

### Pass 5: Validation

Run the strongest available checks in this order:

1. Parse and syntax validation.
2. Import validation.
3. Formatting and lint checks.
4. Unit tests for stable helpers and modules.
5. A small representative test-mode execution.
6. A clean-kernel notebook execution.
7. Artifact validation.
8. Plot display and file validation.
9. Result invariants and baseline comparisons.
10. Performance and resource sanity checks.

A formatter or linter passing does not prove notebook quality. A notebook must also execute and display meaningful results.

### Pass 6: Final Review Report

Report only:

- Scope inspected.
- P0, P1, and P2 findings fixed.
- Intentional behavior changes.
- Validation commands or execution paths and results.
- Before and after counts for major slop indicators.
- Remaining blockers or unvalidated paths.

Do not report generic compliments. Do not say "should work." Use measured evidence or mark it unvalidated.

## 6. Long Notebook Review Protocol

Use this protocol for notebooks over roughly 80 cells, 2,000 source lines, or any size that exceeds the agent's reliable working context.

### 6.1 Create a Review Ledger

Maintain a temporary ledger with one entry per cell:

```yaml
- cell_id: stable-cell-id
  index: 0
  heading: Section name
  purpose: One sentence
  reads: [variables, files, artifacts]
  writes: [variables, files, artifacts]
  external_calls: [modules, processes, endpoints]
  findings: [rule IDs]
  status: inventoried | reviewed | fixed | validated
```

The ledger is review state, not notebook content. Do not paste it into the notebook.

### 6.2 Review in Bounded Chunks

- Review no more than 25 code cells or 500 source lines in one repair chunk.
- Before each chunk, reread this file and the global ledger.
- Search the entire notebook before renaming, moving, or deleting a variable, function, artifact, path, heading, or stage.
- Update the ledger immediately after each chunk.
- Re-run the directly affected cells or tests after each chunk.
- Run a final global pass after every chunk is complete.

### 6.3 Preserve Global Context

The ledger MUST track:

- Definitions and uses across cells.
- Current parameter sources.
- Run-mode behavior.
- Stage dependencies.
- Artifact lineage.
- Model identity.
- Data splits.
- Background process lifecycle.
- Plot and display behavior.
- Status constants and their meaning.

The AI MUST NOT drift in later chunks. The same comment, reporting, visualization, formatting, and dynamic-value rules apply to the final cell as strictly as to the first.

### 6.4 Completion Gate

A long-notebook review is complete only when:

- Every cell is marked reviewed.
- Every P0, P1, and P2 finding is fixed or explicitly blocked.
- Cross-cell references still resolve.
- The notebook executes from a clean kernel in test mode.
- The final notebook output identifies the active run and configuration.
- No stale outputs remain.

## 7. Severity Levels

- **P0, Critical:** Wrong results, data corruption, credential exposure, destructive writes, train-test leakage, false measured status, model identity mismatch, or unrecoverable resource behavior.
- **P1, High:** Hidden execution, silent failure, stale cache reuse, non-reproducible state, incorrect dynamic output, orphan process, missing artifact validation, or a notebook that cannot run top to bottom.
- **P2, Medium:** Excessive comments, prints, docstrings, headings, wrapping, hidden but inspectable helper logic, poor naming, unnecessary abstraction, weak progress, or unreadable output.
- **P3, Low:** Minor formatting, naming polish, optional visual refinement, or non-blocking simplification.

Fix all P0, P1, and P2 findings during an unslop review unless blocked by missing information or environment access.

## 8. Comments, Docstrings, And Explanatory Prose

### Comments

- **COM-001** Comment the reason, constraint, invariant, source, workaround, or side effect.
- **COM-002** Do not comment an obvious assignment, import, loop, condition, save, display, or function call.
- **COM-003** Do not repeat the code in English.
- **COM-004** Do not repeat the preceding markdown heading.
- **COM-005** Do not use multi-line code comments for narrative that belongs in markdown or project documentation.
- **COM-006** Do not preserve historical failure stories inside live code. Reference an issue, test, or design note when the history is still relevant.
- **COM-007** Keep a comment adjacent to the exact behavior it explains.
- **COM-008** Delete stale comments immediately when behavior changes.
- **COM-009** Avoid section-banner comments inside a notebook when markdown already provides structure.
- **COM-010** Do not comment every import. Comment only non-obvious side effects or compatibility constraints.
- **COM-011** Do not use comments to justify a hard-coded value. Move the value to configuration and validate it.
- **COM-012** A code cell normally needs zero or one short comment block. More requires a real complexity reason.
- **COM-013** `TODO`, `FIXME`, and `HACK` comments MUST identify the missing condition, issue, or removal trigger.
- **COM-014** Do not add comments solely because another rule says every cell needs one.

Wrong:

```python
# Free memory is the most common reason the notebook appears to hang, and a server may
# hold most of the device. The remaining memory must serve every process and context,
# so cells can queue without failing, which can look like a hang.
free_gib = get_free_memory()
```

Right:

```python
free_gib = get_free_memory()
required_gib = estimate_required_memory(model, training_config)
```

Explain the operational meaning once in markdown. Show the current values in runtime output.

### Docstrings

- **DOC-001** Use a one-sentence docstring for a small notebook helper.
- **DOC-002** Expand a docstring only when the function has a non-obvious contract, side effects, exceptions, units, shape requirements, or public reuse.
- **DOC-003** Do not make a docstring longer than a simple function merely to narrate implementation history.
- **DOC-004** Do not duplicate parameter names and types already expressed clearly by type hints unless the contract adds information.
- **DOC-005** Do not explain line-by-line implementation in a docstring.
- **DOC-006** Public library functions MAY use a standard structured docstring format. Notebook-local helpers SHOULD remain concise.
- **DOC-007** A helper that needs a long essay to be understood probably needs a simpler interface or a design note outside the function.

Wrong:

```python
def save_figure(fig, name):
    """Show a figure inline and write it to disk.

    This function saves first, then displays, then closes, because a previous version
    closed the figure too early and the user could not see it. It also prevents figures
    from accumulating during long notebook runs and reports every stage of the process.
    """
```

Right:

```python
def save_figure(fig, name: str) -> Path:
    """Display and save a figure."""
```

### Prose Placement

- **PRO-001** Static explanation belongs in markdown.
- **PRO-002** Runtime facts belong in output.
- **PRO-003** Detailed design history belongs in version control, an issue, or a design document.
- **PRO-004** Error remediation belongs in a concise exception plus a linked log or diagnostic function.
- **PRO-005** Do not predict a result in markdown that the following cell has not measured.
- **PRO-006** Observations written after execution MUST cite displayed or saved results from the current run.

## 9. Formatting And Line Wrapping

- **FMT-001** Do not split a human-language sentence across adjacent string literals solely to meet a source-width target.
- **FMT-002** Shorten a message or convert it to structured fields instead of creating a paragraph-length print.
- **FMT-003** Let markdown paragraphs reflow naturally. Use one source line per paragraph unless a real hard break is intended.
- **FMT-004** Wrap code structure at logical boundaries: arguments, collection items, boolean clauses, and chained operations.
- **FMT-005** Do not use manual spaces to create visual columns in source code.
- **FMT-006** Use dataframes or formatted result objects for tabular output.
- **FMT-007** Avoid deep staircase indentation. Extract a named expression or function when it improves the control flow.
- **FMT-008** Do not pack multiple operations onto one line with semicolons.
- **FMT-009** Use consistent formatter output, but override or refactor formatter-hostile prose rather than accepting unreadable string fragments.
- **FMT-010** Keep user-facing output lines concise enough to scan, not artificially wrapped to a fixed code width.
- **FMT-011** Use named intermediate values when an f-string contains complex indexing, function calls, or repeated expressions.
- **FMT-012** Do not vertically align assignments or comments with hand-inserted spaces.
- **FMT-013** Do not create a multi-line call when the complete call is short and readable.
- **FMT-014** Do not force a long call onto one line when its arguments represent separate concepts.
- **FMT-015** A code cell should contain one coherent operation, not an arbitrary maximum number of lines.

Wrong:

```python
print(f"  WARNING: {free_gib} GiB free is below the {required_gib} GiB this notebook "
      f"needs to work comfortably. Cells will queue behind whatever holds the device "
      f"rather than failing, which is indistinguishable from a hang.")
```

Right:

```python
status = "blocked" if free_gib < required_gib else "ready"
print(f"[GPU] status={status} free={free_gib:.1f} GiB required={required_gib:.1f} GiB")
```

Put the explanation of `blocked` in markdown or a short diagnostic function.

## 10. Runtime Output, Logging, And Progress

### Three-Phase Reporting

This is the most heavily weighted requirement in the standard. Someone scrolling the cell output MUST be able to follow what the run is doing, on what data, and with what result, without reading the source.

- **OUT-016** Every code cell MUST report before its work: what is about to run, the inputs, the key parameters, and the expected output or side effect.
- **OUT-017** Every code cell MUST report during its work: what is being processed right now, with counts, running metrics, elapsed time, and the paths being written.
- **OUT-018** Every code cell MUST report after its work: shapes, counts, metrics, artifact paths, pass or fail, and elapsed time.
- **OUT-019** Every phase line MUST name its subject and carry current values. `[LOAD] starting` is not a report. `[LOAD] source=data/train.parquet columns=37` is.
- **OUT-020** Scale the during phase to the work and never drop it: a progress bar for an iterable, one line per named step for multi-step work, a heartbeat carrying elapsed time for work with no item count.
- **OUT-021** A cell holding one fast operation still reports all three phases, and its during line states what it is processing.
- **OUT-022** Report the same three phases inside a function that a cell calls for its main work, so the detail survives being moved out of the cell.

### Output Content

- **OUT-001** Every output line MUST contain current information, a current decision, or a current warning.
- **OUT-002** Do not print static essays, implementation history, or generic reassurance.
- **OUT-003** Do not print `done`, `ready`, `loaded`, or `complete` without naming the operation and reporting useful dynamic evidence.
- **OUT-004** Prefer structured `key=value` fields for operational output.
- **OUT-005** Include units on timings, memory, sizes, rates, and counts.
- **OUT-006** Distinguish `MEASURED`, `ESTIMATED`, `CONFIGURED`, `CACHED`, `SKIPPED`, `BLOCKED`, and `FAILED`.
- **OUT-007** Report an artifact path once per event, in the helper or in the caller, not twice for the same write.
- **OUT-008** Display the full resolved configuration as an object or dataframe rather than one print per parameter.
- **OUT-009** Display dataframes with `display` and a bounded row count; keep full logs and stack traces in the log file and print the log path.
- **OUT-010** Preserve the full diagnostic in a log or exception. Do not hide it behind arbitrary truncation such as `[:160]`.
- **OUT-011** Every code cell MUST produce output. No cell is silent.
- **OUT-012** A long or state-changing cell MUST show live progress or a heartbeat.
- **OUT-013** A cell that only defines helpers, imports, or configuration MUST still report what it defined: the names, the resolved values, or the counts.
- **OUT-014** Use `flush=True` on during-phase output so progress appears while the cell runs rather than when it finishes.
- **OUT-015** Do not state the same number in both a print and a displayed dataframe in the same cell.

Recommended status forms:

```text
[LOAD start] source=data/train.parquet expect_columns=37 dtypes=configured
[LOAD step] file=3/12 rows_so_far=41,208 elapsed=2.6 s
[LOAD done] rows=128,420 columns=37 nulls=318 memory=184.2 MiB elapsed=9.4 s
[TRAIN start] epochs=10 batch=32 lr=3.0e-4 device=cuda:0 params=1,310,721,024
[TRAIN step] epoch=3/10 loss=0.8421 tokens_per_s=18,430 gpu_mem=42.7/47.5 GiB
[TRAIN done] epochs=10 best_val_loss=0.5107 elapsed=1,842.7 s
[SAVE done] artifact=models/run_004/checkpoint_003 size=8.2 GiB elapsed=41.6 s
[FIGURE] path=figures/run_004/loss_curve.png points=10 size=61.4 KiB
[SKIP] stage=landscape reason=disabled_by_config
[FAIL] stage=distillation returncode=1 log=runs/run_004/logs/distillation.log
```

### Progress

- **PRG-001** Use one progress bar for one long iterable or phase.
- **PRG-002** Update progress with changing metrics such as loss, rate, accuracy, throughput, memory, or remaining work, and name the item or batch in the bar description.
- **PRG-003** Let the bar carry the per-item detail through its description and postfix instead of printing a line for every item.
- **PRG-004** Use time-based or batch-based refresh intervals to avoid output overhead.
- **PRG-005** For work with no natural item count, emit a concise heartbeat containing elapsed time and current state.
- **PRG-006** Nested progress bars require a clear analytical need. Avoid them by default.
- **PRG-007** Warnings during a progress bar MUST use a progress-safe output method.
- **PRG-008** The final summary MUST report completed count, failed count, elapsed time, and primary result.
- **PRG-009** Do not combine a progress bar, per-item prints, a spinner, and verbose logger for the same work.
- **PRG-010** A progress bar MUST reflect actual completed work, not scheduled work.

Example:

```python
started = time.perf_counter()
print(f"[EVAL start] items={len(items)} grader={grader.name} device={device}", flush=True)

with tqdm(total=len(items), desc="Evaluate", unit="item") as progress:
    correct = 0
    for item in items:
        correct += evaluate(item)
        progress.update(1)
        progress.set_description(f"Evaluate {item.id}")
        progress.set_postfix(accuracy=f"{correct / progress.n:.3f}" if progress.n else "n/a")

print(f"[EVAL done] completed={len(items)} accuracy={correct / len(items):.3f} elapsed={time.perf_counter() - started:.1f} s")
```

The start line names the inputs, the bar carries the during phase item by item, and the final line reports the result with its elapsed time.

### Logging

- **LOG-001** Verbose operational detail belongs in a log file.
- **LOG-002** The notebook shows a concise summary and the log path.
- **LOG-003** Logs MUST include timestamp, run identifier, stage, severity, and message.
- **LOG-004** Do not log secrets, tokens, private URLs, or full credential-bearing commands.
- **LOG-005** Use bounded in-memory buffers. Stream full logs to disk.
- **LOG-006** Preserve exceptions and child-process output in full.
- **LOG-007** Avoid configuring global logging in a way that changes unrelated libraries.
- **LOG-008** Do not add logging to every function. Log stage boundaries and meaningful events.

## 11. Dynamic Values And Hard-Coded Claims

- **DYN-001** Any number shown as a current result MUST be calculated or read from the active run.
- **DYN-002** Model parameter count, checkpoint size, memory requirement, device count, free memory, row count, token count, percentage, duration, throughput, and artifact size MUST be dynamic.
- **DYN-003** A literal used as a tunable threshold MUST live in the top-level configuration with a unit and name.
- **DYN-004** A configured threshold MUST be printed as configured, not measured.
- **DYN-005** An estimate MUST expose its assumptions or formula.
- **DYN-006** Historical numbers MUST include a version or date and MUST NOT appear in live status output.
- **DYN-007** Do not print statements such as "this takes under a minute" unless the current run measured that duration.
- **DYN-008** Do not print statements such as "the previous stage wrote 59 GiB" from a hard-coded string. Read the artifact or remove the claim.
- **DYN-009** Do not embed a model-size label such as `30B` as a live fact when model metadata can provide the actual parameter count.
- **DYN-010** Do not claim that available memory is sufficient from one simplistic threshold. Report measured free memory, an explicitly derived or configured requirement, and the decision.
- **DYN-011** Distinguish absent data from a failed measurement.
- **DYN-012** Distinguish zero from missing.
- **DYN-013** Do not use `value or fallback` when zero, `False`, or an empty string is a valid value. Use an explicit `is None` check.
- **DYN-014** Do not hard-code absolute paths, ports, device identifiers, or environment names inside stage logic.
- **DYN-015** When a value cannot be measured, output `unmeasured` with the reason.

Example:

```python
weight_gib = model_parameter_count * bytes_per_parameter / 2**30
optimizer_gib = estimate_optimizer_memory(model_parameter_count, optimizer_config)
required_gib = weight_gib + optimizer_gib + activation_reserve_gib
status = "train" if free_gib >= required_gib else "insufficient_memory"

print(f"[GPU] status={status} free={free_gib:.1f} GiB weights_est={weight_gib:.1f} GiB optimizer_est={optimizer_gib:.1f} GiB activation_reserve={activation_reserve_gib:.1f} GiB")
```

The line breaks above follow code structure. They do not split one prose sentence into arbitrary fragments.

## 12. Python Structure And Maintainability

### Imports and Dependencies

- **PY-001** Group standard-library, third-party, and project imports.
- **PY-002** Remove unused imports.
- **PY-003** Avoid importing symbols only for undocumented side effects.
- **PY-004** Do not mutate `sys.path` with a hard-coded project path. Install the package or configure the environment explicitly.
- **PY-005** Record the resolved package path and version for project code used by a research run.
- **PY-006** Avoid broad optional-import fallbacks that change semantics silently.
- **PY-007** Do not replace notebook display behavior with a print fallback.
- **PY-008** Pin or lock dependencies for reproducible runs.
- **PY-009** Verify the installed API before using a library call.
- **PY-010** Do not invent configuration keys, class methods, or return fields.

### Names and State

- **PY-011** Use names that describe the domain object and unit.
- **PY-012** Include units in names when ambiguity is possible, such as `timeout_s`, `memory_gib`, or `rate_hz`.
- **PY-013** Do not use a leading underscore for a variable that is consumed by later notebook cells.
- **PY-014** Do not reuse generic names such as `result`, `data`, `df`, `tmp`, or `out` across unrelated stages.
- **PY-015** Avoid hidden mutation of global objects.
- **PY-016** Group stage results in a clearly named dataclass, typed dictionary, or result object when this reduces cross-cell state.
- **PY-017** Do not create a global registry merely to avoid passing a small number of explicit values.
- **PY-018** Keep notebook state inspectable.
- **PY-019** Do not shadow built-ins such as `list`, `id`, `type`, `input`, or `filter`.
- **PY-020** Remove dead variables, dead branches, and debug remnants.

### Functions and Abstractions

- **PY-021** Create a function when logic repeats, needs testing, isolates a side effect, or has a clear domain contract.
- **PY-022** Do not create a function for one obvious line solely to make the notebook look organized.
- **PY-023** Keep functions focused on one responsibility.
- **PY-024** Make inputs and outputs explicit.
- **PY-025** Avoid functions that depend on many mutable notebook globals.
- **PY-026** Use type hints on reusable interfaces and non-obvious return structures.
- **PY-027** Do not type every trivial local variable.
- **PY-028** Prefer a small result object over a loosely structured nested dictionary when fields have stable meaning.
- **PY-029** Do not add a class when a function or dataclass is sufficient.
- **PY-030** Delete wrappers that only rename another function without adding a contract.

### Control Flow and Expressions

- **PY-031** Prefer early validation and direct control flow.
- **PY-032** Avoid deeply nested conditionals.
- **PY-033** Use explicit `is None` checks for optional overrides.
- **PY-034** Use parentheses to make mixed boolean logic unambiguous.
- **PY-035** Avoid truthiness checks when empty, zero, and missing have different meanings.
- **PY-036** Do not use `metrics={...} or None`; a non-empty dictionary is always truthy.
- **PY-037** Avoid broad comprehensions with side effects.
- **PY-038** Avoid repeated expensive property or function calls inside f-strings.
- **PY-039** Do not compare floating-point results for exact equality unless the values are discrete by construction.
- **PY-040** Validate collection emptiness before division, indexing, minimum, maximum, or percentage calculations.

## 13. Jupyter Notebook Design

### Notebook Purpose

- **NB-001** A notebook is an executable research narrative, not a disguised production application.
- **NB-002** Keep the analytical and decision flow visible in the notebook.
- **NB-003** Move stable reusable utilities to tested modules, but keep stage-defining transformations, metrics, decisions, and experiment configuration visible.
- **NB-004** Do not shorten the notebook by hiding the important work in opaque imports.
- **NB-005** Do not generate and execute Python source strings.
- **NB-006** Do not use `exec`, `eval`, `runpy`, or `python -c` for normal notebook stages.
- **NB-007** Jupytext MAY be the source of truth, but notebook semantics remain primary.

### Recommended Flow

A serious data science notebook SHOULD contain:

1. Objective, research question, and expected artifacts.
2. Environment and run identity.
3. Central parameter and configuration block.
4. Data source inventory and validation.
5. Data inspection and quality checks.
6. Transformations with before and after evidence.
7. Baseline or control.
8. Training or analysis with live progress.
9. Evaluation with sample size and uncertainty.
10. Error analysis.
11. Visualization of the data, the processing, and the results at every stage.
12. Artifact and reproducibility summary.
13. Remaining limitations and unmeasured paths.

### Cells and Headings

- **NB-008** Use headings for conceptual stages, not every code cell.
- **NB-009** Do not pair every three-line code cell with a three-line markdown cell.
- **NB-010** A definition cell reports what it defined in the same cell rather than in a separate confirmation cell.
- **NB-011** Split a cell when operations have distinct rerun boundaries, outputs, failure modes, or analytical purposes.
- **NB-012** Combine cells when they are inseparable parts of one small operation.
- **NB-013** A cell that creates a result MUST display that result, and MUST plot it when the result has shape, distribution, or a time course.
- **NB-014** A cell that only defines reusable code MUST still print the names it defined.
- **NB-015** Avoid cells that exist only to update stage bookkeeping unless the state transition itself is analytically important.
- **NB-016** Keep the parameter cell easy to find and edit.
- **NB-017** Do not introduce new tunables in later cells.
- **NB-018** Keep cell dependencies top to bottom and explicit.
- **NB-019** Do not rely on a variable left over from an earlier exploratory run.
- **NB-020** Use stable cell identifiers when tooling supports them.

### Test Mode

- **NB-021** Test mode MUST execute the same functions and branches as full mode with smaller data, fewer steps, fewer epochs, or a smaller model.
- **NB-022** Test mode MUST NOT replace execution with a message that the stage is "described rather than run."
- **NB-023** A stage skipped because a dependency is unavailable MUST be marked `SKIPPED` or `BLOCKED`, not complete.
- **NB-024** Test mode MUST still validate artifacts, status transitions, displays, logging, and cleanup.
- **NB-025** Differences between test and full mode MUST be explicit parameters.

Wrong:

```python
if run_mode == "test":
    print("Test mode: training is described rather than run")
else:
    train_model(...)
```

Right:

```python
train_rows = full_train_rows if run_mode == "full" else full_train_rows[:test_row_limit]
epochs = full_epochs if run_mode == "full" else test_epochs
train_result = train_model(train_rows, epochs=epochs)
```

### Output and Display

- **NB-026** Use `display` for dataframes, rich result objects, and figures.
- **NB-027** Do not use `print(dataframe)` as the primary table display.
- **NB-028** Display relevant columns and a bounded number of rows.
- **NB-029** Do not dump full datasets into output.
- **NB-030** Plots MUST appear inline during execution.
- **NB-031** Save every figure to disk in addition to displaying it, under a run-attributed path.
- **NB-032** Display or show a figure before closing it.
- **NB-033** Avoid double display from both an explicit call and a trailing figure expression.
- **NB-034** A saved figure helper MUST return the artifact path and keep its output concise.
- **NB-035** Do not claim that a plot exists merely because a file write call was issued. Validate the file.
- **NB-036** Do not retain stale notebook outputs after code or parameter changes.
- **NB-037** Stored outputs SHOULD identify the run identifier and configuration hash when attribution matters.

### Clean Execution

- **NB-038** Execute from a clean kernel before release.
- **NB-039** Restart-and-run-all MUST work in test mode.
- **NB-040** Validate that outputs appear under the correct cells.
- **NB-041** Detect use-before-definition and out-of-order execution.
- **NB-042** Final results MUST come from the current execution, not imported or manually entered summaries.
- **NB-043** The final cell MUST identify primary artifacts, run status, unresolved stages, and elapsed time using dynamic values.
- **NB-044** Do not state that a restart "costs about" a fixed amount. Report the measured bootstrap duration from the current run.

## 14. External Modules, Subprocesses, Model Calls, And Background Work

### Imported Project Logic

- **MOD-001** Stable reusable primitives MAY live in modules.
- **MOD-002** Core experiment decisions, data transformations, training parameters, evaluation definitions, and result interpretation MUST remain visible or be linked to a clearly versioned implementation.
- **MOD-003** Record the imported module path, package version, source commit, and dirty state when results depend on local code.
- **MOD-004** Do not import dozens of project modules merely to make the notebook appear declarative.
- **MOD-005** Prefer a small public package interface over direct imports from every internal module.
- **MOD-006** Do not move code into a module only to reduce notebook line count.
- **MOD-007** Imported functions used for critical stages MUST have tests.
- **MOD-008** The notebook MUST show the parameters passed into critical imported functions and the result returned.
- **MOD-009** Do not hide generated commands, data selection, metric definitions, or status decisions inside an opaque helper.

### Subprocesses

- **PROC-001** Use a direct Python call in the kernel by default.
- **PROC-002** Use a subprocess only for dependency isolation, a true external command-line tool, process-level resource isolation, or required concurrency.
- **PROC-003** Invoke a version-controlled script file. Do not embed multi-line Python in `python -c`.
- **PROC-004** Keep subprocess depth to one level unless the architecture requires more and is documented.
- **PROC-005** Show the executable, script path, safe arguments, working directory, environment differences, process identifier, and log path.
- **PROC-006** Never use `shell=True` for constructed commands.
- **PROC-007** Use `shlex.join` when displaying a command.
- **PROC-008** Do not expose secrets in displayed commands.
- **PROC-009** Stream useful progress while writing the complete output to a log file.
- **PROC-010** Use a bounded in-memory tail, not an unbounded list of every output line.
- **PROC-011** A wait on a subprocess MUST follow the `TMO` rules below: a stall window that covers output streaming, never a guessed total duration.
- **PROC-012** On a stalled process, terminate the process group, wait for cleanup, and report the log path.
- **PROC-013** Check the return code and fail the stage on non-zero exit.
- **PROC-014** Do not truncate the only copy of an error.
- **PROC-015** Close pipes and file handles.
- **PROC-016** Do not call `wait(timeout=...)` only after a blocking read loop has already waited indefinitely.
- **PROC-017** Record elapsed time with a monotonic clock.
- **PROC-018** Validate expected artifacts before reporting success.

For a short command:

```python
completed = subprocess.run(
    command,
    cwd=work_dir,
    env=child_env,
    text=True,
    capture_output=True,
    check=True,
    timeout=timeout_s,
)
```

For a long training process, use a tested process runner that streams to a file, keeps a bounded tail, enforces the stall window during streaming, terminates the process group once progress stops, and returns a typed result.

### Model And Agent Calls

Inference on this project is local, so tokens cost wall-clock time rather than money. Spend them. A call that carried the full context and took longer is the correct call; a trimmed call that returned sooner is a defect.

- **LLM-001** Route every model, vision, embedding, and agent call through a client that ledgers it. A bare SDK call or raw HTTP post inside stage code is a finding.
- **LLM-002** Ledger one record per call: endpoint, resolved model and revision, every request parameter that shaped the result, the prompt verbatim, the raw response body verbatim, and elapsed time.
- **LLM-003** Record the response whole: content, reasoning or thinking channels, tool calls and their arguments, refusals, logprobs when returned, and every vendor field. A parsed subset rides beside the raw body, never in place of it.
- **LLM-004** Read `usage` and `finish_reason` on every call. Never drop either.
- **LLM-005** Record `prompt_tokens`, `completion_tokens`, `total_tokens`, the cap that was allowed, the fraction of the output budget used, and the headroom left, so an over- or under-subscribed allocation is read off the record instead of guessed.
- **LLM-006** Treat a `finish_reason` of `length` as a named, loud condition. A truncated reply MUST NOT be reported as a complete one.
- **LLM-007** Request usage explicitly on a stream. A stream reports no token counts otherwise.
- **LLM-008** Catch the endpoint's error, ledger it with the error body the endpoint returned, and re-raise. This covers transport failure, an unresolvable model, and an `ok: false` or `error` field inside an HTTP 200.
- **LLM-009** A failed call MUST still record the prompt it sent.
- **LLM-010** Do not convert a failed call into an empty string, a zero metric, a skipped row, or a substituted answer.
- **LLM-011** Default temperature to 0.5 or below to reduce invention. A higher value requires the model card's recommendation, cited where the value is set.
- **LLM-012** Record every sampling parameter that shaped the result. A parameter that was not sent is recorded as absent, never as its assumed default.
- **LLM-013** Do not trim, truncate, or summarize a prompt to fit a context window. Chunk the work into several full-context calls and compose the results.
- **LLM-014** Do not lower a token cap, drop a retrieval step, or substitute a smaller model to make a call finish sooner.
- **LLM-015** Ledger truncation caps default to unbounded. Raise one only to bound disk, never to tidy output.
- **LLM-016** Never write a bearer token or key into a ledger row. Record only that a key was set.
- **LLM-017** Store image and binary payloads already on disk as sha256 plus byte count rather than inline base64.
- **LLM-018** Do not script a model's wording. A prompt supplies goal, constraints, facts, tools, and known failure modes; it MUST NOT dictate an exact sentence, a canned reply, a required opening phrase, or a fixed skeleton to fill in.
- **LLM-019** Constrain schema, required fields, units, and citations when a consumer needs them. Do not constrain phrasing.
- **LLM-020** Do not suppress a reasoning channel or demand brevity to save tokens. Repetitive output is a prompt defect: remove the instruction that caused it rather than adding another.
- **LLM-021** Visualize token usage across a run: tokens per call, the fraction of the budget consumed, and the count of calls that hit the cap.

### Timeouts And Liveness

- **TMO-001** A timeout is a liveness verdict, not a stopwatch. Work MUST NOT be terminated for elapsed time alone.
- **TMO-002** Bound every wait by a stall window, defined as no new token, heartbeat, log line, step, or byte written for that long. Do not bound it by a guessed total duration.
- **TMO-003** The stall window MUST be configuration, with a documented default sized from a measured baseline of the same workload and a citation to the artifact that measured it.
- **TMO-004** Probe liveness before terminating anything, and report what the probe found: process state, device utilization, log mtime, heartbeat age, scheduler job state, and bytes produced since the last check.
- **TMO-005** Use an absolute wall-clock cap only where an outside system requires one. Name the constraint that forces it, size it from the measured baseline with headroom, and do not let it be the first thing that fires.
- **TMO-006** A timed-out call has an unknown outcome. Verify the real end state with read-only probes before reporting; do not report it as failed and do not report it as complete.
- **TMO-007** Do not ride a generic tool or shell timeout with a known-long command. Launch it detached, report its log path, and poll on the stall window.
- **TMO-008** A stall window MUST cover output streaming, so a blocking read cannot outlive it.
- **TMO-009** Do not reset a stall window on retry while a live process is still emitting progress.
- **TMO-010** Slow is not broken. Local hardware is slower than a hosted service, and that alone is never grounds for cancellation.

### Background Processes

- **BG-001** Every background worker MUST have an explicit owner.
- **BG-002** Store its handle and process identifier.
- **BG-003** Report startup with dynamic configuration and log path.
- **BG-004** Expose a health check and last-update time.
- **BG-005** Stop the worker in `finally` or an equivalent guaranteed cleanup path.
- **BG-006** Do not let telemetry, servers, threads, or workers survive a failed run unless persistence is intentional and documented.
- **BG-007** Do not start a second copy when a compatible healthy process is already owned by the run.
- **BG-008** When attaching to an existing service, verify model identity, configuration, endpoint, and ownership.
- **BG-009** A background worker MUST NOT be the only place where critical errors are visible.
- **BG-010** A notebook cell waiting on background work MUST display a heartbeat.

## 15. Configuration, Environment, And Reproducibility

### Configuration

- **CFG-001** Put tunable values in one central configuration.
- **CFG-002** Use explicit units in names and schemas.
- **CFG-003** Validate required keys and value ranges before expensive work.
- **CFG-004** Print or display a compact resolved configuration summary.
- **CFG-005** Hash the resolved configuration used by the run.
- **CFG-006** Store the resolved configuration with artifacts.
- **CFG-007** Use `override if override is not None else configured_value`.
- **CFG-008** Do not scatter environment-variable reads through later cells.
- **CFG-009** Do not introduce magic numerics in stage code.
- **CFG-010** Distinguish a user override from a derived value.

### Environment

- **ENV-001** Set device visibility and other process-start environment variables before importing affected libraries.
- **ENV-002** Changing a process-start variable inside an already running kernel MUST trigger an explicit restart requirement.
- **ENV-003** Setting `PYTHONHASHSEED` inside a running Python process does not reseed that process. Set it before interpreter startup and do not claim otherwise.
- **ENV-004** Do not globally suppress warning categories.
- **ENV-005** Filter only a specific understood warning by category and message or fix its cause.
- **ENV-006** Record Python, package, driver, runtime, GPU, and operating-system versions relevant to the result.
- **ENV-007** Record the project source commit and dirty state.
- **ENV-008** Do not hard-code environment paths such as `/data/shared` or a virtual-environment directory inside analysis logic.
- **ENV-009** Resolve paths from configuration, environment, or package installation.
- **ENV-010** Fail clearly when the expected environment is missing.

### Randomness

- **REP-001** Use one declared seed source.
- **REP-002** Seed each library at the correct process boundary.
- **REP-003** Prefer explicit random generator objects over repeatedly mutating global random state.
- **REP-004** Pass the seed into child processes and distributed workers.
- **REP-005** Record nondeterministic algorithms and hardware effects.
- **REP-006** Do not reset the same global seed mid-workflow unless intentionally reproducing a specific sample.
- **REP-007** Validate deterministic behavior on a small representative run when reproducibility is required.

### Timing

- **TIME-001** Use `time.perf_counter()` for elapsed duration.
- **TIME-002** Use timezone-aware UTC timestamps for event time.
- **TIME-003** Synchronize asynchronous GPU work before starting and stopping a timing interval.
- **TIME-004** Report timing scope and units.
- **TIME-005** Do not derive duration from sample count when actual timestamps are available.
- **TIME-006** Do not compare durations from different scopes as though they were the same measurement.

### Caches and Resume

- **CACHE-001** A cache key MUST include code version, resolved configuration, data identity, model identity, environment identity, and relevant parameters.
- **CACHE-002** Validate artifact existence, schema, size, and identity before reuse.
- **CACHE-003** Do not reuse a cache entry after a parameter or code change that affects the result.
- **CACHE-004** Record whether a result is computed or cached.
- **CACHE-005** A resumed stage MUST report the exact checkpoint and completed step.
- **CACHE-006** Use atomic writes for checkpoints.
- **CACHE-007** Do not mark a stage complete before its checkpoint and metadata are durable.
- **CACHE-008** Distinguish partial, complete, corrupt, incompatible, and missing checkpoints.
- **CACHE-009** Test resume behavior in test mode.

## 16. Data Science And Research Quality

- **DS-001** State the analytical question before the workflow.
- **DS-002** Identify the control, baseline, or comparison required to answer it.
- **DS-003** Inventory real data sources and versions.
- **DS-004** Display schema, shape, representative rows, missingness, duplicates, and key ranges before transformation.
- **DS-005** Validate units and coordinate systems.
- **DS-006** Report row or item counts before and after every filtering, joining, sampling, deduplication, and split operation.
- **DS-007** Report why rows were removed, not only how many remain.
- **DS-008** Preserve stable identifiers through transformations.
- **DS-009** Prevent train, validation, test, and sealed-set leakage.
- **DS-010** Split by the correct grouping unit when rows from one source are correlated.
- **DS-011** Fit preprocessing only on training data when it learns parameters.
- **DS-012** Use the same evaluation items and graders for paired comparisons.
- **DS-013** Verify that compared model identities are different when a difference is claimed.
- **DS-014** Report sample size with every metric.
- **DS-015** Report uncertainty, variance, or repeated-run spread when the metric is stochastic.
- **DS-016** Define each metric and its direction.
- **DS-017** Keep empty output, abstention, invalid output, and incorrect output separate.
- **DS-018** Include error analysis, not only aggregate scores.
- **DS-019** Show representative failures and boundary cases.
- **DS-020** Do not invent data, labels, results, or placeholders that look measured.
- **DS-021** Do not use a planned stage as evidence.
- **DS-022** Validate that an output artifact contains the rows, columns, and metadata expected.
- **DS-023** Record data and model hashes where identity matters.
- **DS-024** Use assertions or explicit validators for critical invariants.
- **DS-025** Keep transformations inspectable enough to support experimentation.
- **DS-026** Do not wrap exploratory analysis in unnecessary application architecture.
- **DS-027** Record the exact parameters and code used for every cited result.
- **DS-028** Distinguish a capability result from a deployment or performance result.
- **DS-029** Do not infer capability from memory fit, throughput, or a proxy metric.
- **DS-030** Do not infer deployment fit from weight size alone.

## 17. Visualization And Notebook Display

Visualization is a primary output of the notebook, not a garnish. A stage that produces numbers and no picture is incomplete.

### Coverage

- **VIS-021** Visualize the data on arrival: distributions, ranges, missingness, class balance, and a sample of the actual items.
- **VIS-022** Visualize every transformation with a before view and an after view of the same quantity, so the change is visible rather than described.
- **VIS-023** Visualize the processing itself: training and loss curves, throughput over time, queue depth, resource use, retry and error counts.
- **VIS-024** Visualize the result: the metric, its distribution, its uncertainty, and the errors behind it.
- **VIS-025** Show a sample of the real items at every stage that changes them: images, frames, masks, spectra, text rows, or records.
- **VIS-026** Prefer an additional view over a paragraph describing what a view would have shown.
- **VIS-027** A stage with no figure MUST state in its output why the stage has nothing to show.

### Construction

- **VIS-001** Every plot MUST have a stated subject: what it shows and what it is for.
- **VIS-002** Choose the chart that reveals the structure most clearly, and add a second view when one chart cannot carry it.
- **VIS-003** Include title, axis labels, units, and a legend when multiple series require one.
- **VIS-004** Use readable figure size and text.
- **VIS-005** Use three-dimensional, faceted, and other advanced views when they reveal structure a flat view hides.
- **VIS-006** Do not use dual axes unless the comparison requires them and the scales are clear.
- **VIS-007** Do not fix axis limits in a way that hides relevant variation.
- **VIS-008** Show sample size or aggregation where it affects interpretation.
- **VIS-009** Plot measured values from the current run.
- **VIS-010** Label estimates and configured thresholds distinctly.
- **VIS-011** Display figures inline before closing them.
- **VIS-012** Save every figure with a deterministic, run-attributed path.
- **VIS-013** Validate that the saved file exists and is non-empty.
- **VIS-014** Do not print a second "figure written" message when the helper already reports it.
- **VIS-015** Close figures after display to prevent accumulation.
- **VIS-016** Do not call layout functions blindly if they generate warnings or alter intended geometry.
- **VIS-017** Avoid project-brand styling that reduces clarity.
- **VIS-018** Use consistent units and labels across comparable plots.
- **VIS-019** Do not render a full dataframe as a plot when a bounded table is clearer.
- **VIS-020** Final plots MUST be reproducible from saved data, not only from in-memory objects.

A concise helper is sufficient:

```python
def save_figure(fig, filename: str, *, dpi: int = 140) -> Path:
    """Display and save a figure."""
    path = figures_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    display(fig)
    plt.close(fig)

    if not path.exists() or path.stat().st_size == 0:
        raise IOError(f"Figure write failed: {path}")

    print(f"[FIGURE] path={path} size={path.stat().st_size / 1024:.1f} KiB")
    return path
```

## 18. Performance And NVIDIA GPU Workloads

### Measure First

- **PERF-001** Measure latency, throughput, utilization, and memory before claiming an optimization.
- **PERF-002** Compare against a baseline using the same data and conditions.
- **PERF-003** Include warm-up behavior when relevant.
- **PERF-004** Separate data-loading, preprocessing, transfer, compute, synchronization, and save time.
- **PERF-005** Do not attribute wall-clock time to GPU compute without measurement.

### GPU Use

- **GPU-001** Prefer NVIDIA GPU libraries when the workload benefits and semantics match.
- **GPU-002** Do not force a GPU path for tiny operations when transfer and initialization dominate.
- **GPU-003** Avoid repeated host-device conversions.
- **GPU-004** Keep data resident on the GPU across compatible stages.
- **GPU-005** Report the active logical device and the resolved physical device where mapping matters.
- **GPU-006** Do not hard-code device `0` throughout the workflow. Resolve the selected device once.
- **GPU-007** Detect and report silent CPU fallback.
- **GPU-008** Synchronize before and after GPU timing.
- **GPU-009** Report measured peak memory, not only current memory after the operation.
- **GPU-010** A memory estimate MUST include the relevant components: weights, gradients, optimizer state, activations, workspaces, key-value cache, communication buffers, and framework overhead as applicable.
- **GPU-011** Label each memory component as measured, estimated, or configured.
- **GPU-012** Do not use one fixed memory floor for every model, dtype, sequence length, batch size, optimizer, or parallelism strategy.
- **GPU-013** Do not call cache-clearing functions as a substitute for fixing live references.
- **GPU-014** Release model, process, and allocation ownership explicitly when a phase ends.
- **GPU-015** Validate dtype and precision behavior.
- **GPU-016** Record compute capability, driver, CUDA runtime, and relevant library versions.
- **GPU-017** Monitor utilization at a sampling interval that does not materially distort the workload.
- **GPU-018** Include throughput per watt or energy only when power sampling is reliable and synchronized.
- **GPU-019** Use representative test-mode shapes so memory and kernel paths remain meaningful.
- **GPU-020** Do not claim an NVIDIA path is faster without a measured comparison.

### Sizing Preflight

- **SIZE-001** A GPU job expected to run longer than the long-run threshold MUST carry a sizing record beside it in which every throughput- or output-shaping parameter has a value, a source (measured, model_card, derived, protocol, or prior_probe), and evidence; a bare value is a defect.
- **SIZE-002** The record MUST be preceded by a probe of the identical code path on a bounded slice inside the allocation the job uses, sampled after a warm-up window, with median and p95 SM utilization, peak memory, power against cap, and the workload counters recorded.
- **SIZE-003** The dominant knob MUST be swept across at least the configured number of ladder points, every point kept, and the job MUST run at the largest point where valid-output throughput still rose and memory headroom held.
- **SIZE-004** A verdict below a floor MUST be NO_GO unless the measured bottleneck is named and the ladder is flat; every check prints detected against configured.
- **SIZE-005** `max_model_len` MUST come from the model's `config.json` bounded by the KV budget; `max_tokens` MUST be derived from the measured completion p99 plus headroom and the card's reasoning budget, never past the window and never lowered to fit; `max_num_seqs` MUST come from the KV token capacity over the mean sequence length; `request_timeout_s` MUST come from the cap over a decode-rate floor. A literal 1000, 1024, 2048, or 4096 cap, a uniform window, a fixed 0.4 or 0.9 memory fraction, or a fixed 300-second deadline is a defect on sight.
- **SIZE-006** Temperature, top_p, and top_k MUST be read from the model card for the mode in use or pinned by a cited protocol, otherwise held at or below 0.5; `seed` MUST travel in every request body; thinking mode MUST be a recorded decision.
- **SIZE-007** Client concurrency MUST equal the scheduled sequence count unless the ladder proves otherwise; a server with nothing waiting and fewer requests running than it schedules is a starved client, not a saturated engine.
- **SIZE-008** A serving container MUST NOT be stopped and relaunched mid-run to try a setting; server-side knobs are settled inside the ladder before the long run.
- **SIZE-009** The job MUST sample its device for its whole life and record a steady state more than the drift tolerance below the probe as an under-utilization incident.
- **SIZE-010** The run's README and decision log MUST cite the sizing record, the probe, and the ladder by path.

### Algorithm and Data Movement

- **PERF-006** Batch remote calls, model inference, and file operations where semantics permit.
- **PERF-007** Vectorize dataframe and array operations.
- **PERF-008** Avoid Python loops over rows.
- **PERF-009** Avoid materializing entire collections only to count them.
- **PERF-010** Avoid repeated scans of large directories or datasets.
- **PERF-011** Use generators or streaming for large inputs when random access is not required.
- **PERF-012** Bound retained logs, predictions, and intermediate tensors.
- **PERF-013** Cache expensive deterministic work with correct identity.
- **PERF-014** Do not cache cheap work that adds invalidation complexity.
- **PERF-015** Measure progress and logging overhead.
- **PERF-016** Avoid over-parallelization that increases contention or memory pressure.
- **PERF-017** Make worker count dynamic and configurable.
- **PERF-018** Validate that parallel output ordering matches downstream assumptions.
- **PERF-019** Use asynchronous execution only when its lifecycle and errors remain observable.
- **PERF-020** Preserve numerical correctness while optimizing.

## 19. Error Handling And Status Accuracy

- **ERR-001** Validate inputs before expensive work.
- **ERR-002** Catch the narrowest expected exception.
- **ERR-003** Preserve the original exception with `raise ... from exc` when adding context.
- **ERR-004** Do not catch `Exception` merely to continue.
- **ERR-005** Do not convert an exception into an empty dictionary, empty dataframe, zero metric, or success status.
- **ERR-006** Do not suppress warnings globally.
- **ERR-007** Do not truncate the only useful error text.
- **ERR-008** Include the failing stage, operation, relevant path, and current configuration in concise error context.
- **ERR-009** Preserve the full traceback in logs.
- **ERR-010** Distinguish failure from unavailable, skipped, blocked, unmeasured, and not applicable.
- **ERR-011** A stage MUST NOT be marked complete when a required validation failed.
- **ERR-012** A non-zero subprocess return code MUST fail the stage unless the code explicitly documents and tests that return code as expected.
- **ERR-013** Retried work MUST use bounded retries, backoff, and visible attempt counts.
- **ERR-014** Do not retry deterministic validation failures.
- **ERR-015** Clean up partial resources after failure.
- **ERR-016** Validate that exception messages themselves use dynamic values.
- **ERR-017** Use assertions for internal invariants, not for recoverable user input.
- **ERR-018** Use explicit exceptions for invalid configuration or data.
- **ERR-019** Do not silently fall back from GPU to CPU, local to remote, measured to cached, or display to print.
- **ERR-020** A final success message MUST be unreachable after a failed required stage.

## 20. Artifacts, Files, And Checkpoints

- **ART-001** Use `pathlib.Path` or an equivalent path abstraction.
- **ART-002** Resolve output roots from configuration.
- **ART-003** Write into a run-specific directory.
- **ART-004** Include run identifier, configuration hash, code identity, schema version, and timestamp in critical metadata.
- **ART-005** Use atomic writes for critical records and checkpoints.
- **ART-006** Validate file existence, non-zero size, and readable format after writing.
- **ART-007** Validate semantic content, not only file existence.
- **ART-008** Do not overwrite a prior run's artifact silently.
- **ART-009** Maintain one artifact manifest.
- **ART-010** Record whether each artifact is generated, cached, resumed, imported, or external.
- **ART-011** Store full logs outside notebook output.
- **ART-012** Use explicit text encoding.
- **ART-013** Clean temporary files after success and failure.
- **ART-014** Do not write the same information into many slightly different files without a clear consumer.
- **ART-015** Prefer open, inspectable formats for research artifacts.
- **ART-016** Version schemas and validate them when loading.
- **ART-017** Include checksums when identity matters.
- **ART-018** Record the source artifact for every derived artifact.
- **ART-019** Do not call a file a checkpoint unless it is sufficient to resume.
- **ART-020** Test checkpoint resume before relying on it.

## 21. Common AI Correctness Failures To Search For

The reviewer MUST search for these patterns even when the code looks polished:

- API calls that do not exist in the installed version.
- Incorrect assumptions about a function's return type or field names.
- Shape and axis mismatches hidden by broadcasting.
- Dtype overflow, underflow, precision loss, or unexpected integer division.
- Unit mismatches such as bytes versus gibibytes, seconds versus milliseconds, degrees versus radians, or physical versus logical GPU identifiers.
- `value or default` replacing valid zero or `False`.
- Mutable default arguments.
- Reused iterators or exhausted generators.
- Off-by-one slicing and inclusive-exclusive boundary errors.
- Unstable ordering from sets, globbing, dictionary construction, or parallel results.
- Joins that duplicate rows or drop unmatched keys without reporting counts.
- Missing-value coercion that changes meaning.
- Timezone-naive timestamps.
- Elapsed timing based on wall-clock time.
- GPU timing without synchronization.
- Runtime seeding that cannot affect the current process.
- Repeated seed resets that create correlated samples.
- Data leakage across grouped sources.
- Evaluation against different item sets.
- Comparing a model to itself under two labels.
- Reporting a cached result as newly measured.
- Marking a skipped stage complete.
- Returning success after a child process failed.
- A model call whose prompt, parameters, or response body was never recorded.
- A model reply cut off at the token cap and accepted as a complete answer.
- A failed model call converted into an empty, zero, or substituted result.
- A prompt trimmed, truncated, or summarized to fit a context window.
- Sampling parameters assumed from defaults rather than read from the request that was sent.
- A prompt that dictates the exact words a model must emit.
- A wall-clock timeout cancelling work that was still making progress.
- A timed-out command reported as finished or failed without a liveness probe.
- A timeout constant that no measurement produced.
- Calling a blocking read before the stall window can take effect.
- Accumulating an unlimited child-process log in memory.
- Truncating the only error message.
- Global warning suppression.
- Silent CPU fallback.
- Silent network or hosted-service fallback.
- Hard-coded file-system paths.
- Hard-coded hardware identities.
- Caches missing code, data, model, or environment identity.
- Partial file writes treated as complete.
- Non-atomic checkpoint updates.
- Figure files written but no inline display.
- Figures displayed twice.
- Figures closed before display.
- Dataframes converted to strings for notebook output.
- Full datasets printed into notebook output.
- Test mode that does not run the production path.
- Placeholder metrics initialized to zero and later reported as measured.
- Empty dictionaries used to mean success, failure, and not run.
- Boolean flags without a reason or provenance.
- Historical facts printed as live diagnostics.
- Configuration claims not verified against the resolved configuration.
- Model labels trusted instead of model metadata and hashes.
- Process attachment without verifying ownership and model identity.
- Background processes without cleanup.
- Errors swallowed in broad `except Exception` blocks.
- Unused imports and dependencies that imply features that are not actually used.
- Progress libraries imported but long stages remain silent.
- Variables with a leading underscore reused across cells.
- Cells that print a fixed sentence carrying no current value.
- Cells that transform data and report nothing before or after.
- Stages whose only evidence is a number, with no figure of the data behind it.
- Comment blocks longer than the operation they explain.
- Function docstrings longer than the function contract.
- String fragments split at arbitrary source-width boundaries.
- Static paragraphs in `print`, `raise`, or warning calls.
- Duplicate explanations across markdown, comments, docstrings, and output.
- Plots with no title, axis labels, or units, so the reader cannot tell what is shown.
- Fixed chart scales that hide variation.
- Performance claims without a comparable baseline.
- Weight-size estimates presented as total deployment fit.
- Device free-memory snapshots presented as peak-memory capacity.
- Output status that says `complete` before artifacts and validations finish.

## 22. Automated Heuristic Scan

The AI SHOULD search the text source for at least the following constructs and inspect every match:

```text
print(
logging.
"""
'''
subprocess
Popen
python -c
shell=True
sys.path.insert
exec(
eval(
runpy
thread
daemon
multiprocessing
asyncio.create_task
asyncio.wait_for
signal.alarm
timeout=
.terminate(
.kill(
temperature
max_tokens
finish_reason
usage
stream=
warnings.filterwarnings
except Exception
time.time(
PYTHONHASHSEED
CUDA_VISIBLE_DEVICES
or CFG
or config
[:160]
[:180]
[-6:]
plt.close
savefig
display(
to_pandas
to_numpy
.cpu()
.get()
```

Also flag:

- Three or more consecutive comment lines in a code cell.
- A docstring over five lines in a function under twenty executable lines.
- A code cell with no `print`, `display`, or figure call.
- A code cell with a single print where the work has a before, a during, and an after.
- A transform, filter, join, split, or scoring stage with no figure call.
- Numeric literals embedded in user-facing status strings.
- A plot cell with no display or show path.
- A saved artifact with no validation.
- A code cell with only static prints.
- A test branch that bypasses the real function.
- A model call with no ledger write beside it.
- A prompt assembled by slicing or truncating a string.
- A timeout or stall window whose value no measurement produced.
- A prompt string containing an exact reply the model is told to emit.
- A stage marked complete from an empty or placeholder result.
- A variable defined in one cell and used much later under a generic or underscored name.
- A heading-to-code ratio that fragments the notebook.
- An unexecuted notebook presented as validated.
- Existing outputs whose run identifier does not match the active code or configuration.

Heuristics identify review targets. They are not automatic proof of a defect. Inspect context before changing code.

## 23. Reference Rewrites

Each pair below shows source that breaks a rule and the form that satisfies it. Copy the shape, not the variable names.

### 23.1 Chatty Environment Output

Wrong:

```python
print("GPU0 pinned before any CUDA-aware import")
print(f"  CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
print(f"  MPLBACKEND stripped from the child environment: {inherited_backend!r}")
```

Right:

```python
print(f"[ENV] cuda_visible_devices={os.environ['CUDA_VISIBLE_DEVICES']} removed_mplbackend={inherited_backend is not None}")
```

Structured fields carry the same facts in one scannable line. Keep the phase prefix so the reader can tell which stage the line belongs to.

### 23.2 Hard-Coded Historical Claims

Wrong:

```python
print("The previous router stage wrote 59 GiB per checkpoint")
```

Right:

```python
checkpoint_size_gib = checkpoint_path.stat().st_size / 2**30
print(f"[CHECKPOINT] path={checkpoint_path} size={checkpoint_size_gib:.2f} GiB")
```

Put historical comparison in a versioned benchmark artifact.

### 23.3 Duplicate Progress

Wrong:

```python
print("Starting evaluation")
for item in tqdm(items):
    print(f"Evaluating {item.id}")
    evaluate(item)
print("Evaluation complete")
```

Right:

```python
started = time.perf_counter()
print(f"[EVAL start] items={len(items)} split={split_name}", flush=True)

failures = 0
for item in tqdm(items, desc="Evaluate", unit="item"):
    try:
        evaluate(item)
    except EvaluationError:
        failures += 1

print(f"[EVAL done] completed={len(items) - failures} failed={failures} elapsed={time.perf_counter() - started:.1f} s")
```

The before and after lines stay. What goes is the per-item print that duplicates what the bar already shows.

### 23.4 False Test Mode

Wrong:

```python
if run_mode == "test":
    print("Training will not run in test mode")
else:
    result = train(full_dataset)
```

Right:

```python
dataset = full_dataset if run_mode == "full" else full_dataset.head(test_rows)
training_steps = full_steps if run_mode == "full" else test_steps
result = train(dataset, steps=training_steps)
```

### 23.5 Optional Override Truthiness

Wrong:

```python
port = port_override or config.port
```

Right:

```python
port = config.port if port_override is None else port_override
```

### 23.6 Wall-Clock Duration Timing

Wrong:

```python
started = time.time()
run_stage()
elapsed_s = time.time() - started
```

Right:

```python
started = time.perf_counter()
run_stage()
elapsed_s = time.perf_counter() - started
```

Synchronize the device around the interval when timing asynchronous GPU work.

### 23.7 Opaque Child Python

Wrong:

```python
subprocess.run([python, "-c", generated_python], capture_output=True)
```

Right:

```python
command = [str(train_python), str(project_root / "tools" / "validate_mask.py"), "--config", str(config_path)]
completed = subprocess.run(command, text=True, capture_output=True, check=True, timeout=timeout_s)
print(f"[VALIDATE] status=passed log_lines={len(completed.stdout.splitlines())}")
```

The script MUST be version-controlled and testable.

### 23.8 Repeated Import Comments

Wrong:

```python
import json  # every record on disk is JSON
import time  # wall clock and elapsed timing
import shutil  # artifact moves and disk checks
```

Right:

```python
import json
import shutil
import time
```

Add a comment only when an import has a non-obvious side effect or compatibility requirement.

## 24. Validation Checklist

### Full-Target Review

- [ ] Every file and notebook cell was inventoried.
- [ ] Every active rule file was read.
- [ ] Cross-cell definitions and uses were mapped.
- [ ] External modules, processes, services, and artifacts were mapped.
- [ ] P0, P1, and P2 findings were fixed or explicitly blocked.

### Correctness

- [ ] The installed APIs were verified.
- [ ] Inputs, shapes, dtypes, units, and devices were validated.
- [ ] Status transitions match actual execution.
- [ ] Skipped, cached, planned, estimated, blocked, and measured states are distinct.
- [ ] No placeholder or empty result is reported as success.
- [ ] Comparisons use matching items, metrics, and model identities.
- [ ] Data leakage checks passed.

### Dynamic Truth

- [ ] Every displayed current number is measured, derived, or read from the current run.
- [ ] Estimates are labeled and expose assumptions.
- [ ] Configured values are labeled as configured.
- [ ] Historical values were removed from live status output.
- [ ] Paths, devices, ports, counts, sizes, timings, percentages, and memory values are dynamic.
- [ ] Zero, missing, absent, failed, and unmeasured are not conflated.

### Readability

- [ ] Redundant comments were removed.
- [ ] Notebook-helper docstrings are proportionate.
- [ ] Human-language strings are not wrapped into arbitrary fragments.
- [ ] Static prose is in markdown, not prints.
- [ ] Duplicate markdown, comments, and docstrings were removed.
- [ ] Names are descriptive and include units where needed.
- [ ] Cross-cell variables do not use misleading temporary names.
- [ ] Unused imports, variables, branches, and helpers were removed.
- [ ] The review cut redundant source and added the reporting and figures the run was missing.

### Notebook Quality

- [ ] The notebook runs top to bottom from a clean kernel in test mode.
- [ ] Test mode executes the same path with reduced work.
- [ ] Long operations show one useful progress surface.
- [ ] Every code cell reports before, during, and after, with current values in every line.
- [ ] Every stage displays at least one figure, or states why it has nothing to show.
- [ ] Raw data, each transform, the processing itself, and the results are all visualized.
- [ ] Dataframes display cleanly.
- [ ] Plots display inline and save successfully.
- [ ] Figures are closed after display.
- [ ] Outputs match the current run identifier and configuration.
- [ ] Headings reflect conceptual stages without fragmenting every cell.
- [ ] Core analytical logic remains visible.

### Processes and Resources

- [ ] Every subprocess has a justified purpose.
- [ ] No normal stage uses generated Python or `python -c`.
- [ ] Child commands, working directories, environment differences, logs, return codes, and stall windows are handled.
- [ ] Stall windows apply during output streaming, and a liveness probe precedes every termination.
- [ ] No wait is bounded by a guessed total duration.
- [ ] A timed-out call is reported as unknown until read-only probes settle it.
- [ ] Child logs are bounded in memory and complete on disk.
- [ ] Background processes have handles, health checks, and cleanup.
- [ ] No process, server, figure, file, socket, or GPU allocation is orphaned.

### Model And Agent Calls

- [ ] Every call went through the ledgering client.
- [ ] Prompt, every request parameter, and the raw response body are recorded verbatim.
- [ ] `usage` and `finish_reason` were read, and calls capped at the token limit are named as such.
- [ ] Token counts, the allowed cap, budget fraction, and headroom are recorded and plotted.
- [ ] Temperature is 0.5 or below, or a cited model card recommends otherwise.
- [ ] No prompt was trimmed to fit a window; oversized work was chunked into full-context calls.
- [ ] Errors were ledgered with the endpoint's own body and re-raised, never absorbed.
- [ ] No credential appears in any ledger row.
- [ ] No prompt dictates the exact wording of a reply.

### Reproducibility

- [ ] Resolved configuration is saved and hashed.
- [ ] Code, data, model, environment, and artifact identities are recorded.
- [ ] Seeds are applied at the correct process boundaries.
- [ ] `PYTHONHASHSEED` is not falsely claimed to affect the running kernel.
- [ ] Duration uses a monotonic clock.
- [ ] GPU timings synchronize correctly.
- [ ] Caches and checkpoints validate identity before reuse.
- [ ] Resume behavior was tested.

### Performance

- [ ] Performance claims have measured baselines.
- [ ] CPU-GPU transfers are minimized.
- [ ] Large operations are batched, vectorized, streamed, or cached appropriately.
- [ ] Logs and intermediate results are bounded.
- [ ] Worker counts and device selection are configurable.
- [ ] Silent CPU fallback is detected.
- [ ] GPU memory estimates include relevant components and are labeled.
- [ ] Telemetry and progress overhead are reasonable.

### Artifacts

- [ ] Critical writes are atomic.
- [ ] Files are validated after writing.
- [ ] Artifacts include run and configuration identity.
- [ ] Output paths are configurable and run-specific.
- [ ] An artifact manifest exists.
- [ ] Checkpoints are sufficient to resume.
- [ ] Temporary and partial files are handled safely.

### Final Evidence

- [ ] Syntax and import checks passed.
- [ ] Lint and format checks passed where configured.
- [ ] Unit tests passed.
- [ ] Representative test-mode execution passed.
- [ ] Clean-kernel notebook execution passed.
- [ ] Artifact and plot validations passed.
- [ ] Remaining unvalidated paths are listed exactly.
- [ ] The final report contains no unsupported "works," "done," or "passed" claims.

## 25. Required Final Review Report Format

Use this structure after repairing code:

```markdown
# MORTAL Review

## Scope Inspected
- Files:
- Notebook cells:
- External modules:
- Processes and services:
- Artifacts:

## Critical and High Fixes
- [Rule ID] Location: defect, repair, validation evidence.

## Medium Fixes
- [Rule ID] Location: defect, repair, validation evidence.

## Intentional Behavior Changes
- Change:
- Reason:
- Validation:

## Before and After
- Code lines:
- Comment lines:
- Docstring lines:
- Cells with no output:
- Cells missing a before, during, or after report:
- Stages with no figure:
- Figures displayed and saved:
- Headings:
- Subprocess calls:
- Hard-coded runtime claims:
- Static prints carrying no current value:

## Validation
- Command or execution path:
- Result:
- Artifacts checked:
- Clean-kernel result:

## Remaining Blockers
- Exact blocker:
- Affected path:
- Validation still required:
```

Do not include a compliment section. Do not list unchanged code that was already acceptable. Focus on defects and proof.

## 26. Canonical AI Review Request

Use this prompt with the target code:

```text
Read MORTAL_RULES.md in full and treat it as binding, then work these steps in order.

1. Scope. Review the complete target: every notebook cell, every imported project module a core stage uses, every subprocess entry point, every configuration source, and every artifact path.
2. Inventory. Build the pass 0 inventory, plus the review ledger if the target is a long notebook, before editing anything. Verify and reuse whatever the harness already supplies instead of rebuilding it.
3. Findings. Give each finding one rule identifier and one severity. Fix every P0, P1, and P2 in place, and leave a repair that changes behavior stated plainly in the finding.
4. Priority. Correctness first, then dynamic values, then three-phase reporting and visualization at every stage, then reproducibility, performance, and concise readable source.
5. Removal. Delete redundant comments, oversized notebook-helper docstrings, sentences wrapped at an arbitrary source width, static prints that carry no current value, hard-coded runtime claims, false test-mode branches, hidden core logic, and stale output.
6. Addition. Add the before, during, and after reporting each cell is missing, and the figures each stage is missing, including a view of the raw data, of every transform, of the processing, and of the results.
7. Validation. Run the strongest checks available, including a clean-kernel test-mode execution.
8. Report. Return the MORTAL Review report in the required format with its evidence. Anything not executed is unvalidated, never complete.
```

## 27. Final Gate

The code is not ready when it merely looks cleaner. It is ready when:

- The current run can be followed stage by stage from the cell output alone.
- Every code cell says what it is about to do, what it is doing, and what it produced.
- The data, the processing, and the results are all visible as figures, not only as numbers.
- The source can be understood without reading a wall of comments.
- Every important number can be traced to its source.
- Every model call can be replayed from its ledger row, and its token budget can be judged from what the row recorded.
- Every long operation shows useful changing progress, and nothing was killed while it was still producing it.
- Every prompt passes context rather than the words to say back.
- Every plot appears inline and is reproducibly saved.
- Every stage status tells the truth.
- Test mode exercises the real path.
- Core data science logic is visible.
- Performance claims are measured.
- Failures remain failures.
- A clean kernel reproduces the result.
- The AI can show exactly what it inspected, fixed, and validated.
