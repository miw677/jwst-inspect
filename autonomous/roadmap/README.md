# Group 3 roadmap page

One page the team reads to see what we have built, what is missing, what we exchange with Groups 1 and 2, and how we iterate toward the final product. It is published by GitLab Pages from the `roadmap` branch of this repository and is private to project members.

## How it is put together

| Piece | What it is | Who edits it |
| --- | --- | --- |
| `ROADMAP.md` | The words: the problem statement, the loop, the five stages, every card with its evidence paths. The single source the page is built from. | anyone on the team, by pushing to the `roadmap` branch |
| `data/` | Copies of Group 2's scoring records (`g2_flight_captures_*_summary.json`, their `report.md`) and an excerpt of their model release. The scoreboard and the gap charts are drawn from these. | whoever refreshes the scores (see below) |
| `export_roadmap.py` | Turns `ROADMAP.md` and `data/` into `app/public/data/roadmap.json`, `scores.json` and a placeholder `live.json`. Standard library only. Inline text becomes typed tokens, so the page never renders raw HTML. | rarely |
| `app/` | The page: React 18, TypeScript, Vite. It renders itself in the browser from the three JSON files and re-reads `scores.json` every five minutes and `live.json` every two. | when the page itself changes |
| `inline_build.py` | Folds a build into one HTML file with the data seeded inside, for sending a render to someone without a server. | rarely |
| `/.gitlab-ci.yml` (repository root) | Two jobs, `export` then `pages`, that run only on the `roadmap` branch and publish `public/`. | rarely |

Every card has a `- *Who:*` line. Empty, it renders nothing; with names on it, the card shows them as a chip with the date the line last changed (git blame) and the floating panel lists who is on what. The + on a card opens a dialog with two buttons: copy the Who line with your name added, and open `ROADMAP.md` in GitLab's editor on that card's Who line (the exporter records each line number; CI rebuilds the page on commit). The board issue remains the formal assignment. Paths in the words follow three conventions, explained on the page itself under "How to read this page".

## Updating the page

- **Words.** Edit `ROADMAP.md` and push to `roadmap`. Keep the structure: `## Stage N — title`, `### Card N.M — title · state · state`, bullets `- *Have:*`, `- *Missing:*`, `- *Who:*` (on every card, empty until someone adds their name; names separated by commas), `- *Iterate:*`. The line `**Where we are:** Stage N.` sets which stage is lit.
- **Scores.** Copy the newest `summary.json` from `/data/groups/benchmark/records/g2_flight_captures_*/flight_eval*/` on the workstation into `data/` (keep the record name in the file name) and push. The page shows the latest reading and keeps the history.
- **Live state.** `live.json` is meant to be written by a publisher job on the workstation (queue, verdicts, who claimed which card). Until that job exists the page shows nothing live. Its shape is in `app/src/types.ts` (`Live`).
- **Nothing here touches `main`.** The runtime, its tests and its guides are unaffected by this branch, which is why pushes to it need no qualification or merge request.

## Running it locally

```bash
cd autonomous/roadmap
python3 export_roadmap.py ROADMAP.md data app/public/data
cd app && npm ci && npm run dev          # http://localhost:5173
npm run build                            # dist/ is what Pages publishes
python3 ../inline_build.py dist ../roadmap_app.html   # optional single-file render
```

## Pages access

After the first pipeline on `roadmap`, a Maintainer sets Settings → Pages → Access control to "Only project members". The URL is shown on the same settings page.

## Provenance of the numbers (2026-10-19)

- Group 2's recommended checkpoint: `/data/groups/benchmark/records/g2_v2_deeplab_package_20261015/` (`model_card.md`, `release.json`).
- Their scoring of that checkpoint on 1,100 RT/PT capture pairs flown with our CLI: `/data/groups/benchmark/records/g2_flight_captures_optionB_22900/` (frames resized to 1920×1080) and `/data/groups/benchmark/records/g2_flight_captures_optionB_aspect_23062/` (1920×1600). The captures themselves: `/data/groups/benchmark/runs/option_b_updated_lighting_seeds_50_54_20261017/`.

## Words conventions added on 2026-10-26

- A piece labelled `*In short:*` at the top of a section, or a labelled piece whose label ends with `, in short` (for example `*Why the brain matters for R2P, in short:*`), is the one-line lead shown on the page; the full paragraph with the plain label stays in the file and opens behind the ⓘ next to the lead.
- A card heading state that starts with `done <date>` clears the card (stamp, struck title, one line with the evidence path, moved to the end of its stage); `next up` is the priority mark for the Option B-first set.
