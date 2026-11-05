# Temu Colab

Temu Colab is the project's notebook workspace. It is a Jupyter notebook several people can edit at the same time, the way a shared document is edited: the same cells, the same outputs, live cursors, and a colour on the text each person typed.

Code runs in a **session**, which is a Slurm job holding a kernel. Each person can start their own session and work alone. A group can also share one session: one job, one kernel, and everyone invited runs cells in it. Several groups can do both of those things at once, on different notebooks, without waiting on each other.

Temu sits in the notebook. Ask Temu questions in the right-hand panel, or invite Temu in as a coding buddy who edits cells the way a teammate would. Chat and agent in that panel are the same Temu: every send is one durable task, and a long answer can be stopped.

It runs only on the workstation, reached over LAN or Tailscale. Nothing here is on the public internet.

The screenshots below are the live app, captured as a member account. They walk through the screen, the buttons, Compute, invites, Temu chat, and Temu as a coding buddy.

## Contents

- [1. Getting In](#1-getting-in)
- [2. The Screen](#2-the-screen)
- [3. Toolbar And Buttons](#3-toolbar-and-buttons)
- [4. How Several People Work At Once](#4-how-several-people-work-at-once)
- [5. Files And Notebooks](#5-files-and-notebooks)
- [6. Who Can Open A Notebook](#6-who-can-open-a-notebook)
- [7. Compute: Starting Your Own Session](#7-compute-starting-your-own-session)
- [8. Inviting People](#8-inviting-people)
- [9. Sharing One Session](#9-sharing-one-session)
- [10. What You Are Allowed To Ask For](#10-what-you-are-allowed-to-ask-for)
- [11. Scheduling Ahead](#11-scheduling-ahead)
- [12. The Session Timer, Adding Time, And Idle Sessions](#12-the-session-timer-adding-time-and-idle-sessions)
- [13. Running Code](#13-running-code)
- [14. Live Editing](#14-live-editing)
- [15. Comments And Review](#15-comments-and-review)
- [16. Temu](#16-temu)
- [17. Temu As A Coding Buddy](#17-temu-as-a-coding-buddy)
- [18. Huddle](#18-huddle)
- [19. Exporting And Saving](#19-exporting-and-saving)
- [20. History And Undo](#20-history-and-undo)
- [21. How It Works Underneath](#21-how-it-works-underneath)
- [22. When Something Goes Wrong](#22-when-something-goes-wrong)
- [23. WhatsApp Updates](#23-whatsapp-updates)

## 1. Getting In

- **Sign in:** run `temu-colab` in a terminal on the workstation, or double-click the Temu Colab icon on your desktop (every account has it, and it is also in the application menu). It prints a one-time link; open it and the browser stays signed in for a month.
- **No password:** the workstation account is the identity. The command proves who you are by writing a file only that account could have written.
- **From a laptop:** SSH in, run `temu-colab --url`, and open the printed link on the laptop. Tailscale has to be up.
- **Several people at once:** each person signs in as themselves. There is no shared login. Two browsers on two accounts is how a pair works together.
- **Your badge:** the sidebar shows your name and team, taken from the Unix group (Digital Twin, Benchmark, or Autonomous).

## 2. The Screen

![The Temu Colab workspace: NVIDIA wordmark and your name on the left, notebook tabs across the top, cells in the center, Temu's photo in the corner.](assets/screenshots/temu-colab/01-workspace.png)

- **Left sidebar** has a persistent navigation rail for **Files**, **Notebooks**, **Contents**, and **History**, plus a content pane. Labels stay visible in a wide workspace. Hover or focus previews a hidden pane when the pointer supports hover; click or tap pins it. The left toggle hides the pane without removing the rail. Team rows in the pane invite a whole team to the open notebook in one click.
- **The foot of that rail** carries **Compute**, **Settings**, and the pane toggle, so both pages stay one click away whether the pane is pinned or hidden. The NVIDIA mark at the top of the rail also opens Compute.
- **Center** is a row of tabs above the full available workspace width. **Compute** is always there and is where sessions start. **Settings** is always there and is where font size, editor colours, and optional WhatsApp updates live. Every notebook that is opened becomes its own tab, so several notebooks stay open at once.
- **Command deck** groups every notebook action under Run, Kernel, Navigate, File, Export, Collaborate, Jensen, and Workspace. Groups stay fully labeled while they fit. A complete group becomes its own labeled trigger when space is tight; hover it with a mouse, focus it from the keyboard, or tap it to open its commands.
- **Right panel** holds **Temu** (the assistant), **GPUs** (live card status), **Changes** (this notebook's history), **Comments** (every thread in the open notebook), and admin-only **Metrics**. Its tool rail remains available at every width, with the panel toggle at the foot of the rail. Hover or focus previews a hidden panel with a fine pointer; click or tap pins it. The right toggle hides the panel without removing its rail.
- **Responsive docks** keep every capability available. Wide workspaces dock both open panes and let both resize. Medium workspaces dock the left pane and overlay the right pane. Compact workspaces overlay both panes while both rails and toggles remain available. Escape or a click outside closes an overlay.
- **Both side panel widths are remembered.** Drag a docked divider; double-click it to reset. Moving to a compact workspace does not overwrite either stored width.
- **The yellow banner** under the toolbar appears when this notebook has no live job. **Start a session** jumps to Compute. Do not start a second job if Compute already shows one you can use.

![The Contents tab lists headings and code cells in order. Click a row to jump. Queued is amber, running is green, errors are red.](assets/screenshots/temu-colab/05-contents.png)

## 3. Toolbar And Buttons

The bar above the cells is the control surface for the open notebook. Its width is measured from the notebook area, so resizing either side panel can expand or compact complete groups without hiding individual actions.

- **Title** is an editable field. Click it, type, click away to save the name.
- **Who can open** (owner and admin only) is Private / My team / Everyone. An invite does not change this. Everyone else sees a locked label.
- **Saved / Unsaved** says whether the live document has pending edits. Next to it, **Newest**, **Newer on disk**, or **No file** is the disk pill.
- **Run:** Run all, Interrupt, and Restart. Run all queues every code cell top to bottom; Run all and Restart become votes when other editors are present.
- **Kernel:** the conda environment (`jwst-base`, `jwst-dt`, and the rest). A live session switches in place.
- **Navigate:** Go to running reports the current session's live and waiting state and jumps to its active cell. Waiting is neutral status text, not an alert. Go to error turns red only when this session has a real failed cell and jumps to the most recent failure.
- **File:** Save, Save as, Load from disk when available, Autosave, Refresh, Fullscreen, and the markdown-format commands while a markdown cell is focused. `Ctrl+S` also saves.
- **Export:** HTML, PDF, Notebook, and Python.
- **Collaborate:** Show or hide comments, All comments, Invite, Huddle, and the live people count plus avatars. Click an avatar to jump to that person's cell.
- **Temu:** Ask Temu, Temu Buddy, and Temu Watch. When Temu is already in the notebook, the only buddy action is Remove Temu.
- **Workspace:** Compute, GPUs, Settings, Changes, and admin-only Performance.

When a group is compact, mouse hover or keyboard focus opens its floating command palette immediately. Click or tap the group to pin or close it. Arrow keys move through commands, and Escape or a click outside closes the palette. There is no catch-all More menu.

On each cell, the icons on the right are:

- **Play** runs that one cell immediately.
- **Comment** opens a thread rail on that cell.
- **Delete** removes the cell (restore it from Changes).
- **Edit** on a markdown cell switches it to source. Double-click the rendered text does the same.
- Hover or select a cell for **Run below**, **Improve**, **Move**, **Review**, **Change**, **Copy**, **Undo**, and **Redo**. While Temu is in as a buddy, an extra **Hand to Temu** action queues that cell for his review; Review and Change keep working as normal.

The compact **+ code** and **+ markdown** controls between cells insert a new cell there without adding a large break between cells.

![Settings: background colour, brightness, font size, and the five code themes. Changes apply as you move the sliders.](assets/screenshots/temu-colab/03-settings.png)

- **Font size** is Smaller / Larger or the slider. `Ctrl+Minus` and `Ctrl+Plus` do the same from anywhere. `Ctrl+0` restores the default.
- **This session** on Settings lists jobs this account already holds, with the same interrupt / restart / terminate controls as the timer.
- **WhatsApp Updates** on Settings is opt-in. Temu can text the roster number for this Unix account when a cell hangs, errors, or finishes a long step. The number is never typed here.
- **Temu Watch** is scoped to the open notebook. Its status card confirms the controller connection, exact session and cell, how long monitoring has been active, heartbeat age, last update, and next check. The icon and text pulse only while a real watcher task is looking; an enabled but idle watch does not flash. Open the card to turn the watch off.

## 4. How Several People Work At Once

Two patterns are first-class. Use the one that matches the work. Both can run on the workstation at the same time.

- **Own session (default for solo or a second kernel):** open or create a notebook, go to **Compute**, start a session. That job is yours. Play runs your kernel. Nobody else uses those slices unless you invite them.
- **Shared session (one kernel for a pair or a team):** one person starts a session on the notebook, then **Invite**s the others (or clicks a team row). Invitees see the owner's job on the timer and press Play there. Do not start a second allocation because you were invited; the slices that look taken are already the shared job.
- **Several groups at once:** Digital Twin, Benchmark, and Autonomous can each have their own notebooks and their own jobs. A notebook defaults to **My team**, so the other two teams do not see it in Notebooks and cannot open it. Invite a person or a team when you want them in.
- **Several notebooks at once:** keep more than one tab open. Each notebook binds its own job. The timer picker says which job the front notebook is using. Starting a second session is for a second kernel, not for a second notebook that can reuse a job you already hold.
- **What is shared and what is not:** the notebook text, outputs, comments, huddle, and Temu buddy are per notebook. The Slurm job is per session. Inviting someone to the notebook lets them edit. Inviting them while a session is live also lets them run that job.
- **Cap:** each member may hold two live sessions. End one before starting a third. Sharing a teammate's session does not count against your cap.

## 5. Files And Notebooks

- **Open a file by clicking it** in the Files tab. Roots are Home, Shared (`/data/shared`), Groups (`/data/groups`), and Scratch. A notebook Temu Colab already knows opens; if that file on disk is newer than the live copy, the file is loaded. Anything else (`.ipynb` or a percent-format `.py`) is imported on first open. The admin can type any absolute path.
- **New notebook:** the new-notebook icon at the top of the Files tab, or the new-tab icon on the tab bar. A new notebook is visible to your team. Change that with **Who can open** next to the title.
- **New folder:** available inside the file picker when you open or save.
- **Save** writes the notebook back to its file; **Save as** opens a picker so you choose the folder and type only the name. `Ctrl+S` does the same. A cell that is still running keeps its output on screen and in the file; Save does not interrupt it or start it over.
- **Where to put team work:** save under the team tree in Groups (`/data/groups/...`) so the file lives with the team. Home is fine for personal scratch. Shared is for project-wide files.
- **Autosave is on.** Edits stay in the live notebook as you type. When the notebook has a file, that file is written a couple of seconds after the last edit, unless the file on disk is already newer; then autosave and Save both stand aside so they do not overwrite those edits.

![The Notebooks tab lists what this account can open. A private or team or everyone badge on the row says who else can see it. Team rows at the bottom invite a whole group.](assets/screenshots/temu-colab/04-notebooks.png)

## 6. Who Can Open A Notebook

The owner (and an admin) set this with **Who can open** next to the title. An invite grants access without changing the setting.

- **Only me and people I invite** (`private`): only the owner, people who were invited, and admins. Use this for a draft that is not ready for the team.
- **My team** (`group`): everyone in your Unix team (Digital Twin, Benchmark, or Autonomous), plus anyone invited from another team. This is the default for a new notebook.
- **Everyone on the workstation** (`everyone`): every project member can open and edit it. Use this only when the notebook is meant for all three teams.
- **Invite does not flip visibility.** A private notebook stays private; the named people (or the named team) are added to its member list.
- **Older notebooks** created before this default may still be marked everyone. The owner can tighten them with the same control.

## 7. Compute: Starting Your Own Session

Code runs in a **session**: a Slurm job holding a kernel, allocated to you. The **Compute** tab is where sessions begin.

![Compute: start now or schedule later, pick slices of the shared team card, partition, wall clock, kernel, working directory, CPUs, and memory, then Start session.](assets/screenshots/temu-colab/02-compute.png)

- **Quick start** is the top of the page: one-click cards for allocations you have used before. Each says whether it can run right now. **Run** starts that allocation; **Pin** keeps the configuration under a name you choose.
- **New allocation** is the form in the screenshot: **Start now** versus **Schedule for later**, then GPU slices, job settings, and **Start session**. The green box says whether this request is inside the review-free envelope.
- **The GPU tile is the shared team card.** It shows how many of the card's 32 slices are free, how much of its memory is really in use, and who holds the rest. No administrative card is offered, so the number you pick, inside your ceiling, is what the scheduler will grant.
- **If the tile is missing,** the page says why: your login is not routed to an instance yet. A CPU-only session still starts; tell the admin (`apmc5`) to add the mapping.
- **Working directory** is where the kernel starts, so a notebook under Shared is not forced to run from Home. **browse** opens a folder picker.
- **A running job is enough.** Open any notebook and it uses a live session you already own. Compute lists those jobs first with **Use with** the notebook you have open. Do not start a second allocation because the notebook is new.
- **After it is running:** go back to the notebook tab and press Play. The timer above the notebook should name the job.

![The GPUs panel on the right is the same live card status, without leaving the notebook.](assets/screenshots/temu-colab/14-gpus.png)

## 8. Inviting People

Invite shares the **open notebook**. If that notebook already has a live session, the same invite also shares that job.

![The Invite dialog: invite a whole team in one click, or tick named people, add a note, and send. Slack is queued when the account is linked.](assets/screenshots/temu-colab/10-invite.png)

- **Invite one or more people:** press **Invite** in the Collaborate group. Tick names, add an optional note, send. They can open the notebook from Notebooks or from the link in Slack.
- **Invite a whole team:** click that team's row in the left sidebar, or press a team button inside the Invite dialog. Everyone in that Unix group is added in one click.
- **What they get:** access to the notebook (edit, comments, huddle, Temu). If a session is live, they also get that job on their timer: Play runs it, and every result records who ran it.
- **What they do not get:** they cannot end the job, add time, or change visibility. Those stay with the owner (and the admin).
- **Slack:** they get a Slack message from Temu with the link when their Slack is linked. Anyone marked "no Slack" in the list still gets the invite inside Temu Colab; only the Slack message is missing until the admin links them (`sudo jensen-slack-link add`).
- **They sign in as themselves.** There is no guest mode. They run `temu-colab` on their own account, open the notebook, and start typing.
- **The yellow notice** in the dialog tells the truth: if no session is attached, invitees can read and edit but cannot run until someone starts a job.

## 9. Sharing One Session

Use this when two or more people should run the **same** kernel (same variables, same GPU slices, same outputs).

1. One person opens the notebook and starts a session on Compute (or binds a job they already hold with **Use with** / **Use job**).
2. That person presses **Invite** and picks the others, or clicks the team row.
3. Each invitee signs in, opens the same notebook, and checks the timer: it should show the owner's job, not "Start a session".
4. Anyone invited presses Play. The cell runs on that shared job. The output names who ran it.
5. Live editing is already on; see section 14. Run all and Restart need every present editor to approve; see section 13.

- **Do not start a second session** after you were invited. That takes another slice allocation and gives you a different kernel. If the timer says start a session while Compute already shows the owner's job, press **Use job** on the timer.
- **Leave the shared job running** while people are in the notebook. Idle stop still applies if nobody has the notebook open and nothing is running (section 12).
- **Your own session stays yours.** Being invited to a teammate's notebook does not replace a job you already started on a different notebook.

## 10. What You Are Allowed To Ask For

These are the scheduler's rules, not this app's. The full policy is in `slurm_policy.md`.

- **Your GPU pool is the shared team card.** Every group's jobs run on the same card, divided by slices and a memory budget; the scheduler's guaranteed floor is what a notebook session can count on.
- **A slice** is 1/8 of your group's instance, about 3 GB of VRAM. The instance holds 8; up to 6 are for your group's jobs and 2 carry the always-warm Omniverse seat.
- **A notebook session may take** up to 2 slices on `interactive` and 4 on `batch` and `long`, minus whatever you already hold on the instance. The wizard offers exactly that, and only counts the instance can start right now, so a size in the menu does not queue behind a teammate.
- **Notebook sessions do not burst.** A notebook holds its allocation for its whole wall clock whether or not it is running anything. If you need more slices, put the work in a `batch` job with a real time limit: an `sbatch` job may take the guaranteed 4 slices, or burst to 16 on a short job when the card is quiet (`slurm_policy.md` section 5).
- **More than your instance** is an administrative-card window: ask the admin, with the job and the reason (`slurm_policy.md` section 12).
- **The review-free envelope** is 2 slices, 8 CPUs, 32 GB, 8 hours, on `interactive` or `batch`. Inside it your session starts immediately; outside it the approval gate reviews the job first, keeps its place in the queue, and releases it on its own. The wizard tells you which one you are about to get before you press the button.
- **Nothing administrative is offered to members.** The second RTX PRO 6000, the L4, the A2, and the admin's spare instance belong to the admin alone; only `apmc5` can hold them. Members see their own group's instance and nothing else.

## 11. Scheduling Ahead

- Switch the wizard to **Schedule for later** and pick a date and time. Slurm holds the job until then.
- Because availability is judged at the start time, the whole guaranteed range is selectable, not just what is free this minute.
- **Predicted windows** are listed underneath: the app reads the end times of the jobs currently holding slices and tells you when each count is expected to free up, naming the job and the person. "Use this" fills in that time for you. These are estimates from wall-clock limits, so a job that finishes early frees its slices early.

## 12. The Session Timer, Adding Time, And Idle Sessions

- **The timer bar** sits above the notebook whenever it has a live session: state, job id, a live countdown, and a progress bar that turns amber in the last half hour.
- **Add time** is **Less** and **More** next to the countdown (owner and admin only). More queues another step; Less drops a step that has not been sent yet. The wall clock is raised in place, so a long run does not die at its original limit. It is refused when someone else is already queued for those resources, because they were waiting first.
- **The picker on the timer bar** names the job this notebook is using. One live job is enough; pick another only if you started a second kernel. **Use job** on an idle bar attaches this notebook to that running job.
- **Restart kernel** on the timer and on the notebook toolbar restarts the kernel in this job. Variables and queued cells are dropped. The allocation stays. If other editors are in the notebook, Restart is a vote (section 13).
- **Terminate** on the timer and on Compute ends the job and returns its slices (owner and admin only). Settings has the same control.
- **A refresh keeps the bind.** The job is stored against the notebook on the server. Opening that notebook, or reloading it, attaches the same live job again even if the session was started from Compute.
- **Idle sessions stop.** A session nobody is using gives its slices back after an hour. You are warned at 30, 10, and 5 minutes, and **Keep it running** resets the clock. A cell that is running is never interrupted. Someone having the notebook open counts as using it.

## 13. Running Code

- **Run** on a cell and **Run below** for that cell and everything after it. `Shift+Enter` and `Ctrl+Enter` do the same. Those start immediately.
- **Run all** and **Restart kernel** need every person currently editing the notebook to approve. A banner appears; anyone can reject, and if nobody finishes the vote the request expires rather than running on its own. Run below is not a vote.
- **One run at a time.** A second Run or Run all is refused while a cell is running or waiting. The toast names the running cell and how many are behind it. **Go to running** on the toolbar, in Contents, or on the floating control jumps there.
- **Follow run** on the floating control and in Contents scrolls to each cell as the kernel starts it. Turn it off to stay put.
- **Interrupt** stops the current cell and drops every cell still waiting. **Restart kernel** clears every variable, so re-run from the top afterwards. The job stays allocated.
- **Big outputs** stay pinned to the newest line while the cell is running. A long stream is shown as head plus tail; the full text stays on disk.
- **Copy output** sits on every cell result, including errors. It puts the section title, cell number, line range, and the output text on the clipboard.
- **Tail logs** appears only when that execution prints a path that the server verifies as a readable regular log file owned by the session account. One source opens directly; several sources open a picker. The output stays on the left and a read-only live log tail opens on the right, stacking below on a compact screen. Drag the divider to resize it.
- **Closing Tail logs** stops only the read stream. It does not interrupt the cell, restart the kernel, or terminate the Slurm job. Reopening resumes from the current file tail. Rotation or truncation resets the viewer without duplicating old bytes.

![Tail logs follows a verified file beside a running cell and stacks below the output on a compact screen.](assets/screenshots/temu-colab/16-tail-logs.png)

## 14. Live Editing

- **Type in the same cell** as someone else; both sets of changes survive. This is already on whenever two signed-in people have the notebook open. There is nothing to enable.
- **Colour:** each person has a colour on their cursor, their avatar, and the text they typed (a wash and an underline; syntax colours stay). Text written before authorship existed has no author colour.
- **Presence:** the toolbar shows how many people are in the notebook and their avatars. Click an avatar, or a cell's "editing" pill, to jump to the cell that person is on. Temu appears there too when in as a coding buddy.
- **The connection dropped** banner means edits are held locally and will sync when it returns. Keep typing.

## 15. Comments And Review

- **Comment on a cell** with its Comment button (speech bubble on the cell). Only cells with a thread or an active comment composer reserve the 280 px review rail, so uncommented cells use the full center width. In a compact workspace the rail stacks beneath its cell rather than squeezing the editor. Write `@name` to tag someone, and assign the thread to make it a review request.
- **`@jensen`** is the internal mention handle for Temu. If Temu is in as a buddy, that cell goes to the front of the queue (section 17).
- **Delete your own comment** with the delete control on that comment. An admin can delete any comment.
- **Show or hide comments** from the Collaborate group. That hides the rail for the whole notebook; the Comments tab still works.
- **All comments** is a tab in the right panel. It lists every thread in cell order. Click a row to jump to it. **Next** and **Previous** jump through threads.
- **Your queue:** anything assigned to you or tagging you appears under **For your review** in the Notebooks tab.
- **Mark complete:** the assignee or the person who opened the thread closes it, and who closed it and when stays in the record.

## 16. Temu

The photo in the corner, and the **Temu** tab on the right. He can see the whole notebook: every cell, its line numbers, what it defines, what it produced, and what failed.

This section is the **chat** path. He does not write code unless you click Apply. For him to edit cells himself, use the buddy path in section 17.

![Temu chat: context line, preset buttons, model and effort pickers, and the compose box. The photo in the corner opens this panel.](assets/screenshots/temu-colab/07-jensen-chat.png)

- **Ask anything** about the notebook in the compose box, then press **Enter** (Shift+Enter breaks the line; the Send button and Ctrl+Enter also work). Your message appears immediately and Temu shows a pulsing "thinking" indicator until the answer starts, so a send is never a guess. A conceptual question gets a direct answer. When a place in the notebook is actually relevant, the answer names the cell and lines. A suggested edit comes with exactly where it goes; click it and that spot glows gold.
- **Presets** (the row of chips) are the usual jobs: **Full review** against the project's engineering standard, **Explain selection**, **Debug last error**, **Review this cell**, **Review this output**, **Optimize for GPU**, and **Improve markdown**.
- **Model** picks the brain for chat turns. The coder is the default. **Effort** is how hard it thinks (fast / balanced / deep). **chat** answers about the notebook with your chosen model and streams as it writes; **agent** can act on the workstation as a durable platform task that survives restarts, shows live progress lines, and routes its own model by task class (the picker says "model: auto" there instead of pretending your pick applies). Both are the same Temu, and both know the notebook: every send carries the live cell map.
- **Context** at the top of the panel is the live cell map: how many cells and lines he can see, and how many were summarized.
- **Reset** clears the conversation. **Close** hides the panel.
- **Send him an error:** every failed cell has a button that hands him the traceback with its context attached.
- **Review an output:** tables and figures have the same button. Figures are read by the multimodal model, so he describes your actual plot.
- **Improve markdown** rewrites one markdown cell in place. Undo on that cell restores the previous text.
- **Change** on a cell pins Temu to that cell so follow-up questions keep talking about it.
- **Apply to notebook** writes a fenced suggestion into the focused cell. Undo on that cell reverses it.
- **Chat stays on** while he is in the notebook as a buddy; the panel shows his review progress alongside the conversation.

## 17. Temu As A Coding Buddy

Buddy mode puts Temu in the notebook as a reviewer: he reads the cells one by one, in order, and when he finds a worthwhile improvement he leaves a comment on that cell with the proposed replacement. Nothing changes until a person presses **Apply**. Chat, the agent, and Improve all keep working while he reviews.

![Temu as a coding buddy: Temu in the people list, Remove Temu on the toolbar, a green pill on the cell he is reading, and the progress card in the Temu panel.](assets/screenshots/temu-colab/11-jensen-buddy.png)

**Start**

1. Open the notebook. Anyone who can edit it can press **Temu Buddy** in the Temu group.
2. The people count includes Temu, and the cell he is reading shows a green pill.
3. The Temu panel shows a progress card: how many cells he has read of the total, which cell he is on, and his decision for each cell he has finished. Chat stays available underneath it.

**How he reviews**

1. He goes through the cells in notebook order, one per look. Cells tagged `@jensen` (or threads assigned to `jensen`) jump the queue.
2. He skips a cell a person is editing and comes back to it later in the pass.
3. Most cells need nothing; those show as `noop` in the progress card with his reason, and no comment is left.
4. When he proposes a change, the cell gets a comment with his explanation and the proposed code. Press **Apply** to write it into the cell (Undo on the cell reverses it) or **Dismiss** to close it unchanged. Either resolves the thread.
5. He can also leave a plain comment to ask a question without proposing code.
6. When the pass finishes, the progress card says so with the totals. He stays for tagged cells until removed.

**What he never does**

- He never edits a cell himself, never runs a cell, and never presses Run all. Every change goes through your Apply.

**Stop**

- Press **Remove Temu**. Temu leaves the people list; suggestion comments already made stay for review.

## 18. Huddle

![Huddle: a floating call on this notebook with a recording badge, mute, camera, and device pickers. Joining is consent to a transcript.](assets/screenshots/temu-colab/12-huddle.png)

- **Huddle** on the toolbar opens a live call in this notebook: tiles for whoever is on it, mute, camera, and pickers for microphone, speaker, and camera. Anyone who can open the notebook can join. No session is required.
- **Joining is consent to a transcript.** The widget shows a recording badge. Audio is written with a speaker-labelled transcript you can read from the notebook. Video is live only and is not saved.
- **The call stays on this workstation.** Signalling rides the same Temu Colab connection. Browsers never reach a separate meeting port. You need to be on the LAN or Tailscale; there is no path through the public internet.
- **Leave** ends your side of the call. The notebook stays open.

## 19. Exporting And Saving

- **HTML** and **PDF** in the Export group export the notebook with its outputs and figures, in the project's dark theme with thin margins. The file is written to disk and downloaded.
- **Notebook** and **Python** export the notebook itself for git (`.ipynb` and `.py`).
- **Save / Save as** write it into your own files.

## 20. History And Undo

![The History tab on the left is this account's job list only. The Changes tab on the right is this notebook's record: who created it, who edited, who invited.](assets/screenshots/temu-colab/15-changes.png)

- **Changes** in the right panel is this notebook's record: every edit, run, comment, completion, export, invite, buddy action, huddle join, and deletion, with who did it and when.
- **Undo and Redo** sit on every cell. They reverse your typing, a Temu rewrite, and Apply. Ctrl+Z does the same on the selected cell.
- **Restore** in Changes brings back a deleted cell. Nothing is lost silently.
- **History** in the left sidebar is your job history: every session you have run, what it held, how long it ran. Read-only, and only yours.

![The History tab with no sessions yet. After you start a job it lists that allocation here.](assets/screenshots/temu-colab/06-history.png)

## 21. How It Works Underneath

- **Sessions are Slurm jobs.** Starting one submits a job as you, through an audited root broker. The job runs a kernel host that dials back to the app over a WebSocket, so a compute node never needs an open port and the session dies with its allocation.
- **The notebook is a CRDT.** Cell text is a shared data structure, which is why two people can type in one cell without overwriting each other. Outputs are stored separately, because they are large and machine-produced.
- **The assistant reads a per-cell map.** The app maintains a per-cell map of the notebook (id, index, line range, what it defines, run status, a summary) and sends it with every question. On a very large notebook the map compresses to a per-section digest with full detail around what you asked about, and the model is told that happened, so it asks for a cell instead of inventing one.
- **A big question becomes several requests, not a smaller question.** When the cells you asked about do not fit one request, they are split across as many requests as it takes and the answer comes back as **Part 1 of N** and so on, with a combined answer at the end. Nothing is trimmed to make it fit.
- **Every request is recorded.** The exact prompt, the exact reply, and the token counts are written to disk for the admin, which is how a truncated answer or a model error gets diagnosed instead of guessed at.
- **The models run elsewhere.** The coder is served on the Jetson AGX Thor; the reasoning models on the DGX Sparks. That is deliberate: both RTX PRO 6000 cards stay free for notebooks.
- **The app keeps its own files out of your home.** Its database, exports, and the admin's job scripts live under `/data/shared/admin/colab`. The kernel starts in the working directory set on Compute, normally the folder the notebook lives in.
- **Everything is audited.** Broker actions go to an append-only log; notebook actions go to the notebook's own record. Since 2026-08-28 both carry the same request id, so one question can be followed across the app, the model, and any tool it used. Agent-lane turns and WhatsApp watches are durable controller tasks; chat turns are recorded model calls with the exact prompt and reply on disk.

## 22. When Something Goes Wrong

- **"Start a session first"** on a notebook you own: this account has no live job. If Compute already shows a running session, press **Use with** the open notebook, or **Use job** on the timer. Do not start another allocation to free the same slices.
- **"Start a session first"** on a notebook you were invited to: the owner's job should appear on the timer. If it does not, ask them to invite you again while the session is running, then press **Use job**. Do not start your own job for their notebook unless you intend to run a second kernel.
- **After a refresh the notebook looks detached.** Reload once more, or press **Use job** on the timer. The job stores the notebook; a later refresh should come back already attached.
- **A notebook tab that vanished:** a tab you closed stays closed after a reload. Open it again from Files or Notebooks. Tabs you left open stay in the bar across Compute and a reload.
- **A teammate cannot see your notebook:** check **Who can open**. **My team** is only your Unix group. **Only me and people I invite** needs an Invite. **Everyone on the workstation** is visible to all three teams.
- **You can see another team's notebook you did not ask for:** it is marked everyone. Ask the owner to set **My team** or **Only me and people I invite**.
- **A session that never starts:** the Compute page shows the Slurm state and reason. Anything queued behind other work says so.
- **"already ended and cannot be ended again"** means you are looking at a finished session. Finished sessions carry no controls; start a new one.
- **"this account already holds 2 of 2 allowed sessions":** end one on Compute or the timer, or work in a teammate's shared session instead of starting a third.
- **The connection dropped** banner means your edits are held locally and will sync when it returns. Keep typing.
- **A cell hangs:** Interrupt stops that cell and drops every cell still waiting. If that does not help, Restart (a vote if others are present), then re-run from the top.
- **Temu says a model is not answering:** that model's service is down. The message names the host and the service; tell the admin.
- **A buddy suggestion looks wrong:** press **Dismiss** on that comment; nothing was changed. Apply is the only thing that writes the cell, and Undo on the cell reverses it.
- **Tail logs does not appear:** that execution did not print a path that resolved to a readable regular log file under the session owner's allowed roots. The app does not guess a filename or accept a path typed into the browser.
- **A log tail says reconnecting:** the viewer keeps its byte cursor and retries without restarting the cell. A rotated or truncated file resets to the new file tail.
- **Huddle has no picture or sound for a remote peer:** both sides need LAN or Tailscale. There is no public-internet path.
- **Anything else:** tell Arthur, and say which notebook and which cell.

## 23. WhatsApp Updates

Opt-in Temu texts about a live notebook, written after inspecting the cell, not a canned log dump.

- **Roster only.** Settings shows the masked number from the admin roster, or says there is no WhatsApp number on the roster. There is no phone field. A shared notebook texts only members who opted in and who own or are bound to the session.
- **Kinds.** Errors and crashes (including a silent hang), long-running check-ins while a cell is still running, and major step start or finish. Each kind is its own toggle. The check-in interval is chosen from the allowed set on Settings.
- **How it is sent.** Turning the toggle on creates a Temu controller schedule for this Unix account. Kernel errors and long cells create one-shot tasks. Delivery is the controller outbox, then the WhatsApp bridge, then the roster number. The announce spool is not used.
- **Silence.** If nothing important changed, he sends nothing. A hang with no new output and a stale heartbeat is reported even if the notebook still says running.
