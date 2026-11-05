# Problem Statement And Acceptance Tracker

Each team's original problem statement, research questions, hypotheses and acceptance criteria, taken from its proposal and from the sponsor review slides, tracked week by week against the evidence on the workstation so all three teams can see what is met, what is missing, what is planned and what is late.

## Contents

- [1. What Is Here](#1-what-is-here)
- [2. Weekly Update](#2-weekly-update)
- [3. Rules For Each Item](#3-rules-for-each-item)
- [4. Publication](#4-publication)

## 1. What Is Here

- **`tracker.yaml`:** the source of truth. One entry per tracked item, grouped by team and section, each with the original wording, its source in the archived submissions, its status, a direct answer saying where it stands, evidence paths, what is missing, the next step, its due date and its task cards.
- **`build_tracker.py`:** validates the YAML and writes everything below. `check` validates only; `build` also writes.
- **`problem_statement_tracker.md`:** the readable tracker, generated; never edit it by hand.
- **`problem_statement_tracker.csv`:** one row per item with every field, for filtering and dashboards.
- **`history/<date>.csv`:** one snapshot per weekly update (id, group, status, due, days late, owner); the next build lists every change against the latest older snapshot.
- **`summary.json`:** status counts per group, the delayed items and the number of changes.
- **`submissions/`:** the original proposals of the three teams and the three review slides, unchanged, with their sizes and sha256 in `SOURCES.csv`.

## 2. Weekly Update

Run from the repository root in the personal clone with `PY=/data/shared/env/miniforge3/envs/jwst-dt/bin/python`. The tool reads text and YAML only, so it needs no GPU grant.

- **Set the date:** change `as_of` in `tracker.yaml` to the update day.
- **Update each item:** status, answer, evidence, missing, next and due, from the week's sealed records and published assets. An item whose due date has passed must become `met` or `delayed`; the check refuses anything else.
- **Check, then build:** `$PY docs/problem_statements/build_tracker.py check`, fix every problem it prints, then `$PY docs/problem_statements/build_tracker.py build`. The build writes the new snapshot under `history/` and the change list in section 8 of the tracker.
- **Publish:** commit on a topic branch, open a request, and after the merge publish the folder as a new version of `problem_statement_tracker` (section 4).

## 3. Rules For Each Item

- **Statuses:** `met`, `partial`, `in_progress`, `planned`, `not_started`, `delayed`, `missing`, defined at the top of `tracker.yaml`.
- **Evidence:** every `met` item names at least one evidence path, and every path must exist and sit on a published or sealed root. Paths in a member's private home or scratch are refused, because nobody else can read them; seal the run first.
- **Legacy aliases:** no item text cites a path listed in `/data/shared/assets/LEGACY_PATHS.csv` (`TRACKER_LEGACY_PATHS`), because the published copy may not; name the versioned release instead.
- **Owners:** an item without its own `owner` takes the owner named on each of its task cards in the alignment document (`TRACKER_ALIGNMENT`, default `/data/shared/docs/project_alignment.md`).
- **Cards:** every card id must exist in the alignment document (`TRACKER_CARD_PATTERN` sets the accepted form).
- **Completion:** each counted item contributes its status credit (`TRACKER_CREDIT`, default met 1, partial 0.5, in progress 0.25, delayed 0.25, planned, not started and missing 0); a group's completion is the mean credit of its counted items, split into questions (problem statement, subproblems, research questions, hypotheses) and criteria and deliverables, beside the share fully met and the change since the last snapshot. Delay and risk entries are listed but not counted (`TRACKER_COMPLETION_EXCLUDE_KINDS`), because they restate a step of an item already counted. The CSV carries each item's credit and `summary.json` the figures.
- **Wording:** `text` keeps the proposal's own question or criterion; `answer` states the current measured answer with its numbers, never a count of tests or files.

## 4. Publication

The published copy is `/data/shared/assets/digital_twin/problem_statement_tracker/versions/<date>/`, one version per weekly update, with `current` pointing at the latest. It is a verbatim copy of this folder at the merged commit, so its `REPRODUCE.json` names that commit and the command that rebuilds the document from it. Earlier versions stay readable, so the snapshots and the change lists can be compared across weeks.
