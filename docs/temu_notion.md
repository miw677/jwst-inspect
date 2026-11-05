# Temu Notion: Project Management

The project management app for JWST-Inspect, running on the workstation and reached from your browser over Tailscale. One shared teamspace for all three groups: pages, task and milestone databases, per-group boards and timelines that roll up into one master timeline, meeting notes, countdowns, and Temu Jensen built in.

Nothing here leaves the workstation. There is no cloud account, no separate password, and no public internet exposure; your workstation account is your identity.

## Contents

- [Sign In](#sign-in)
- [The Workspace](#the-workspace)
- [Editing Pages](#editing-pages)
- [Customize](#customize)
- [Databases, Boards, And Timelines](#databases-boards-and-timelines)
- [Sharing And Permissions](#sharing-and-permissions)
- [Product Admin And Superadmin](#product-admin-and-superadmin)
- [Temu Jensen Inside The App](#temu-jensen-inside-the-app)
- [Meeting Notes](#meeting-notes)
- [Command Line](#command-line)
- [Rules Of The Road](#rules-of-the-road)
- [Troubleshooting](#troubleshooting)

## Sign In

- **One command:** open any terminal on the workstation (SSH, a JupyterHub terminal, or the remote desktop) and run `temu-notion`.
- **What it does:** it proves to the app who you are (your Unix account, kernel-verified; no password typed anywhere) and prints a one-time sign-in link.
- **Open the link** in your browser (valid for a few minutes, single use). Your browser stays signed in for weeks; re-run `temu-notion` whenever you are signed out.
- **Address:** http://jwst-ws:8800 over Tailscale. If the name does not resolve, use the workstation tailnet IP shown by `tailscale ip -4 jwst-ws` from your laptop.
- **Desktop:** in a remote-desktop session, the Temu Notion icon does the same thing and opens the browser for you.
- **Sign out** from the bottom of the sidebar; that browser then needs a fresh link.

## The Workspace

- **JWST-Inspect HQ:** the home page. Countdowns to content-complete and final release, the program milestone timeline, the master task timeline across all teams, and links to everything else. Click GPU-Hours to open the last verified award snapshot, ranked by productive GPU-hours since the displayed coverage start; every number is shown in GPU-hours, and hovering any value reveals its exact six-decimal figure. Nothing recalculates in the background. Press Play to read the current productive counters and duplicate-aware Slurm allocations, rerank, and run one animation. Windows cover 24 hours, 7 days, 30 days, since coverage, and all time; the info button explains exactly how productive, allocated, efficiency, and coverage are computed. Hover a podium character for a usage summary, and click any character, plaque, or full-ranking row for that member's full breakdown: every window's numbers, the workstation GPUs they used by model, top Slurm jobs by name, and measured per-process activities. Click $ Saved for the cloud cost breakdown with productive versus total dollars, the pinned per-GPU-hour rate, and per-pool and per-member detail.
- **Member characters:** the podium composes the current leaders from face-referenced, full-body characters based on cited hobbies or interests. The complete residency packet is filtered against the 20-person project roster, so unrelated biographies are excluded. Character assets are content-addressed and byte-verified; a missing profile is reported rather than replaced with a generic person or team logo.
- **Group pages:** Group 1 - Digital Twin, Group 2 - Benchmark, Group 3 - Autonomy & R2P. Each carries a live board, timeline, and table filtered to that team's tasks.
- **Team Tasks:** one database with every task (G1-xx, G2-xx, G3-xx, X-xx), its lead, support, window, status, track, dependencies, and milestone. The group views and the master timeline are all views of this one database, so an edit anywhere shows up everywhere.
- **Program Milestones:** M0 through M7, the final release, and the decision points, each with its due date and exit criteria.
- **Team Directory:** everyone on the program with team and roles.
- **Meeting Notes:** notes written by hand plus summaries auto-imported from Temu Jensen's meeting assistant.
- **Private:** pages only you can see, for your own notes and drafts.
- **Search:** Ctrl+K (or the sidebar Search) searches every page, task, milestone, and meeting note you can read.

## Editing Pages

- **Type anywhere:** pages are made of blocks. Press Enter for a new block, Backspace at the start of a line to merge or convert back to text.
- **Slash menu:** type `/` for block types: headings, to-do lists, bullets, numbered lists, toggles, quotes, callouts, code, dividers, images, countdowns, page links, and embedded database views.
- **Markdown shortcuts:** `#`, `##`, `###`, `-`, `1.`, `[]`, `>`, triple backticks, and `---` convert as you type. Inline `**bold**`, `*italic*`, `` `code` ``, and `[links](url)` render for readers.
- **Reorder:** drag the handle at the left of a block. Tab and Shift+Tab indent and outdent list items and toggles.
- **Live collaboration:** edits from teammates appear as they happen, and avatars in the top bar show who is on the page with you.
- **Comments:** every page has a comment thread (top right); resolve a comment when it is handled.
- **Trash:** deleted pages sit in Trash and can be restored; nothing is silently lost. Page history is audit-logged.

## Customize

- **Customize button** (top bar, when you can edit the page): change the page the same way you would in Notion.
- **Cover:** upload or remove a cover image across the top of the page.
- **Icon:** pick a short preset, type an emoji or label, upload an image, or remove the icon.
- **Theme:** set the accent for that page (and its descendants) to green, blue, amber, or red.
- **Wide / Narrow:** toggle content width for non-database pages.
- **HQ Home** is admin-locked; the Product admin and Superadmin can restyle it freely. Group pages stay editable by that group.

## Databases, Boards, And Timelines

- **Views:** every database offers Table, Board, Timeline, Gallery, and List views; tabs sit above the data. Configure lets you filter, sort, and group.
- **Board:** drag cards between status columns to update them.
- **Timeline:** bars laid out on the calendar with a today line and a weeks-to-due count under each date tick. Bar color shows status (gray = not started, blue = in progress, red = blocked, green = done); the faint panel color behind each group's lane shows what it's grouped by (team on the master timeline, type on the milestone timeline). Drag a bar to reschedule it, drag its right edge to change the end date, click to open the task. Groups collapse by clicking their label.
- **Master timeline:** the HQ page shows all teams' tasks in one timeline, grouped per team, above the program milestone lane; each group page shows only its own. Same data, different lenses.
- **Rows are pages:** click any task or milestone to open it as a full page with its properties, description, acceptance bar, and comments.
- **Properties:** status, people, dates, selects, checkboxes, links, and relations (a task points at its milestone and at the tasks it depends on and feeds).

## Sharing And Permissions

- **Everything is readable by every member** except Private pages.
- **Edit scope per page:** Everyone, a specific group, Admin-locked, or Private; the chip in the top bar shows the current scope and editors can change it there.
- **Team tasks are team-owned:** a task row assigned to a team can be edited only by that team's members (and product admins). You can read every team's tasks, boards, and timelines, but not change them, and you cannot assign a task to a team you are not in. Cross-team tasks stay editable by everyone. Temu Jensen follows the same rule, because he acts as you.
- **Defaults:** HQ pages are admin-locked, each group section is editable by that group, Private pages are yours alone.
- **Identity is real:** every edit is stamped with the workstation account that made it. There are no anonymous edits.

## Product Admin And Superadmin

- **Product admin:** Crystal Huang (`chuang`). Full workspace admin inside Temu Notion: HQ and admin-locked pages, seed, customize, timelines and graphs, and source improvements under `/data/shared/admin/temu-notion` (shortcut `~/temu-notion`). She can build and ship app changes with `sudo jwst-temu-notion-install`. Sidebar label: Product admin. Ship guide: ask her or see the workstation copy under her temu-notion `docs/SHIPPING.md`.
- **Superadmin:** Arthur Perotti (`apmc5`). Product admin rights plus workstation infra (env, locked installer, backups) and permanent trash purge. Sidebar label: Superadmin.
- **Admin-locked** pages are editable by both; ask the Product admin for day-to-day workspace and app changes, and the Superadmin for access or environment issues.

## Temu Jensen Inside The App

- **Where:** the TJ button (bottom right) opens a chat drawer on any page; the sidebar entry opens the full-page chat.
- **Same Jensen as WhatsApp:** he recognizes you from your workstation account, automatically, and acts with your own permissions and no more.
- **Questions** are answered instantly from the live project state (timelines, teams, structure, deadlines).
- **Tasks** run through his agent lane: he can read the project docs and readmes, check Slurm, the GPUs, and disk, run commands as you, and create or update pages, tasks, milestones, timelines, and views right here in Temu Notion. A live feed line shows each tool action while he works.
- **He tells the truth:** if something failed or did not run, he says so; if he is not allowed to do something for your account, he says that too.
- **Examples:** "Mark G2-04 in progress and assign it to me", "Create a page under Group 3 with this week's plan", "What is blocking G1-07?", "Summarize the last meeting notes", "How many free GPU slices are there right now?".
- **New conversation:** the Reset button clears your thread (and his memory of it).

## Meeting Notes

- **Automatic:** when Temu Jensen attends a project meeting, the published summary lands in the Meeting Notes database within a few minutes, with its date and source path. A summary withdrawn from the published tree is removed from Meeting Notes.
- **Read-only for members:** everyone can open a meeting note. Only the Superadmin can edit or delete a Meeting Notes row. Deleting a row removes it from Temu Notion and does not delete the published summary.

## Command Line

- **`temu-notion-ctl`** works with the same content from any workstation shell, as you, with your permissions. JSON in and out, so it scripts cleanly.
- **Find things:** `temu-notion-ctl keys`, `temu-notion-ctl gpu-leaderboard`, `temu-notion-ctl search "dataset v0.1"`, `temu-notion-ctl db rows db_tasks --filter Team="Group 2"`.
- **Change things:** `temu-notion-ctl row update <id> --prop Status=Done`, `temu-notion-ctl db add-row db_tasks --title "G2-15 New Task" --prop Team="Group 2" --prop Lead="Crystal Huang"`.
- **Write things:** `temu-notion-ctl page append <id> --markdown "## Notes"`, or `--file notes.md`, or `--file -` for stdin.
- **Help:** `temu-notion-ctl help` lists every command.

## Rules Of The Road

- **The tracker is the record:** keep your task status current; the boards and timelines are what the weekly all-hands walks through.
- **Edit freely, do not vandalize:** everything is attributed and restorable, and scopes exist for a reason. Admin-locked means ask the Product admin first.
- **Big writes go in pages, not chat:** paste findings and plans into pages so search and your teammates can find them.

## Troubleshooting

- **Cannot reach http://jwst-ws:8800:** Tailscale must be connected and your account in the project ACL; try the tailnet IP from `tailscale ip -4 jwst-ws`. Ask the Superadmin if it still refuses.
- **Sign-in link expired:** links are single-use and short-lived; run `temu-notion` again.
- **"You do not have edit rights here":** the page is scoped to a group you are not in, admin-locked, or someone's private page; ask the page owner or the Product admin.
- **Temu Jensen is offline or refuses tools:** the chat still answers questions; tool actions need your account on his roster. Ask the Superadmin to add you.
- **Something looks wrong or lost:** check Trash first, then ask in the team chat; every change is logged and recoverable by the Product admin or Superadmin.
