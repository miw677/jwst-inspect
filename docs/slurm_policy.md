# GPU and Scheduler Policy

Every job on the workstation goes through Slurm, and the shared team GPU is scheduled in slices so several people use it at the same time. This page is the reference for how to ask for what you need, what the limits are, and what to do when something will not start.

## Contents

- [1. What Changed and Why](#1-what-changed-and-why)
- [2. The Cards In This Machine](#2-the-cards-in-this-machine)
- [3. Slices: The Unit You Request](#3-slices-the-unit-you-request)
- [4. Partitions and Time Limits](#4-partitions-and-time-limits)
- [5. Limits That Apply to You](#5-limits-that-apply-to-you)
- [6. The Approval Gate](#6-the-approval-gate)
- [7. Sizing a Request](#7-sizing-a-request)
- [8. Letting jwst-submit Size It for You](#8-letting-jwst-submit-size-it-for-you)
- [9. JupyterHub Profiles](#9-jupyterhub-profiles)
- [10. Idle Notebooks Are Stopped Automatically](#10-idle-notebooks-are-stopped-automatically)
- [11. The VRAM Budget](#11-the-vram-budget)
- [12. Asking for More Than Your Ceiling](#12-asking-for-more-than-your-ceiling)
- [13. Fair Use](#13-fair-use)
- [14. When a Job Will Not Start](#14-when-a-job-will-not-start)
- [15. Command Reference](#15-command-reference)
- [16. Leftover Host Processes](#16-leftover-host-processes)
- [17. Laptop VS Code and Cursor](#17-laptop-vs-code-and-cursor)
- [18. Idle Allocations Are Reclaimed](#18-idle-allocations-are-reclaimed)
- [19. How Many Jobs You May Run at Once](#19-how-many-jobs-you-may-run-at-once)
- [20. The CPU Lane](#20-the-cpu-lane)
- [21. Memory, Swap and Disk Limits](#21-memory-swap-and-disk-limits)
- [22. Team & User Policy](#22-team--user-policy)
- [23. The GPU Plan Gate](#23-the-gpu-plan-gate)
- [24. Borrowing the Admin Card With a GPU Pass](#24-borrowing-the-admin-card-with-a-gpu-pass)

## 1. What Changed and Why

**Newest (2026-10-03): an interactive GPU session over 3 hours carries a measured plan.** A job on `interactive`, and a JupyterHub, editor, or streaming session, whose time limit is over 3 hours is refused at submission without the same `--comment` plan as `batch`, `long`, and `admin`. A session at or under 3 hours stays exempt, and so does an interactive job that omits `--time`, because that partition's default is 1 hour. The seat-pool services and CPU-only jobs stay exempt. See [section 23](#23-the-gpu-plan-gate).

**2026-10-01: a regular account may hold at most 6 slices of the shared team GPU.** The previous ceiling of 12 was what people requested whether or not the work needed it. A job on `interactive`, `batch` or `long` may ask for up to 6 and gets them as soon as they are free, and one account's running jobs hold at most 6 between them. A request that does not name a count stays at 2 slices. JupyterHub and Temu Colab use that same ceiling and that same default. Above 6 is still a named window from the administrator. The administrator's own jobs are not under this ceiling.

**2026-10-01: the administrative RTX PRO 6000 can be borrowed whole with a GPU pass.** For long training such as behavior cloning or PPO, the administrator can issue you a single-use pass that is tied to your account. Redeeming it with `jwst-gpu-unlock` gives you all 32 slices of that card for one day of submissions, and any run you start in that day may continue to its own time limit. The card goes back to the administrator after an hour with no GPU work. See [section 24](#24-borrowing-the-admin-card-with-a-gpu-pass).

**2026-09-26: every member may hold up to 12 slices of the shared team GPU, in one job or across parallel jobs.** The guarantee is now the ceiling: a job asking for 12 slices or fewer on `interactive`, `batch` or `long` gets them as soon as they are free, with no burst conditions and no approval step, and your running jobs together may hold at most 12. You may run up to 12 jobs at once and queue up to 24 per QOS. The same 12 applies from `sbatch`, `srun`, `jwst-submit`, JupyterHub and Temu Colab. The GPU plan gate was loosened with it: it never asks for more workers than fit in the slices you can hold, a job one worker finishes within 30 minutes needs neither more workers nor a ladder, and a ladder needs only as many points as there are worker counts that fit ([section 23](#23-the-gpu-plan-gate)).

**2026-09-24: every GPU workload carries a measured plan, or the scheduler refuses it.** A job on `batch`, `long` or `admin` that asks for a GPU must say, in its `--comment`, how many independent units of work it has, how many workers run them at once, and what one worker measured (time per unit, GPU utilization, peak VRAM), with a worker ladder for anything expected past 30 minutes. The scheduler re-checks those numbers and refuses a job that would run parallelizable work one unit at a time on a mostly idle GPU, overfill its slices, or run long on an unmeasured worker count. It applies to every account, the administrator included, and to every AI agent on every tool, because it sits in the scheduler rather than in any one tool's instructions. JupyterHub, editor and streaming sessions, the `interactive` partition and the CPU lane are unaffected. See [section 23](#23-the-gpu-plan-gate).

**The shared team GPU is one card published as 32 slices.** It drives the workstation monitor and is scheduled as described below: you submit with `--gres=shard:N`, `--gres=gpu:1`, or `jwst-submit`, the scheduler types the request onto the shared card, and you may hold up to 6 slices of it ([section 5](#5-limits-that-apply-to-you)). `jwst-gui isaac` starts your own WebRTC session on demand and `jwst-mcp-setup` lets your IDE or AI agent drive that session (student README section 9.6). CPU jobs are unchanged. `jwst-gui status` shows the mode in force.

**The history in short form:** before 2026-08-02 one GPU job held the whole shared card for its wall clock while everyone queued behind it, sometimes for days. The card was then published as 16 slices, re-cut to 32 on 2026-08-10 after measurement showed that across 715 member jobs **90.6% of the CPU cores requested and 90.3% of the memory requested were never used**, and gained the elastic burst on 2026-08-12 (guaranteed 4, up to 16 when quiet) because the card averaged 3.1 of its 32 slices in use while 89 requests were being clamped.

**GPU work outside Slurm no longer runs at all.** The NVIDIA devices are closed to login sessions by the kernel, so `python train.py` in an SSH session or your own IDE fails immediately rather than quietly competing with scheduled jobs. Your editor and your desktop may start without a job, and they are reset after one hour with no Slurm job and no interactive activity; a laptop reconnect is not allowed to bring them back. See [section 16](#16-leftover-host-processes) and [section 14](#14-when-a-job-will-not-start).

**Your existing scripts still work.** A job that asks for `--gres=gpu:1` is converted to slices automatically and tells you so. See [section 3](#3-slices-the-unit-you-request). A GPU workload on `batch`, `long` or `admin` additionally needs its measured plan from 2026-09-24, and an interactive GPU session over 3 hours needs it from 2026-10-03 ([section 23](#23-the-gpu-plan-gate)); state slices explicitly with `--gres=shard:N` so the plan's slice count matches what runs.

## 2. The Cards In This Machine

**Nothing here changes what you ask for.** The shared team GPU is the same card it has always been and you request it the same way. This section exists so that the names you see in `nvidia-smi` and in an error message make sense.

**The shared team GPU** is the one all member work runs on. It is an NVIDIA RTX PRO 6000 Blackwell Max-Q with 95.6 GB of VRAM, published whole as 32 slices; it also drives the workstation monitor, which is why the console desktop and every native Isaac Sim window render on it. Your GPU jobs run on this card, divided into the slices described below.

**Three other cards are administrative by default:** a second RTX PRO 6000 that carries multi-day training, plus an NVIDIA L4 and an NVIDIA A2 that host resident administrative services. A member request for one is refused unless the project administrator has issued a named, expiring Slurm Policy grant for that account or user. The grant appears in JupyterHub and `jwst-submit`, supplies its required reservation automatically, and cannot outlive its recorded expiry. The second RTX PRO 6000 can also be borrowed whole with a GPU pass ([section 24](#24-borrowing-the-admin-card-with-a-gpu-pass)).

**The cards stay busy independently.** Administrative work never consumes your slices, and your slices never slow it down.

**You will see four cards, and that is expected.** `nvidia-smi` inside a job reports every card in the machine, not just what you were allocated. Your job can only touch what Slurm gave it: `CUDA_VISIBLE_DEVICES` points at the shared team card on every launch path, containers and notebooks included. The extra entries are information, not capacity. `jwst-gpucheck` says which one is yours.

## 3. Slices: The Unit You Request

**One slice** carries a VRAM budget of about 2.9 GB, 1/32 of the shared card (`GPU_SHARD_BUDGET_MIB` in the site shard env; `jwst-gpu-budget` inside a job prints what your grant buys).

**You request slices** with `--gres=shard:N`, exactly where you used to write `--gres=gpu:1`. The scheduler types that request onto the shared card (`gres/shard:user:N`) and, when it changed anything, prints one line telling you so.

**A slice is a real GPU allocation.** Your job gets `CUDA_VISIBLE_DEVICES` set normally, so PyTorch, Isaac Sim, Kit, and Replicator all work with no code change.

**The wall between jobs is scheduling and a memory budget.** A slice count buys your job a share of the card and a memory budget it is held to; a job that grows past its budget is stopped, not its neighbour. See [section 11](#11-the-vram-budget).

**You can ask in gigabytes instead.** `jwst-submit --vram 8G` converts to the exact slice count and prints it, so you never have to divide by 2.9 in your head.

**Reference points at a glance:**

| Slices | VRAM budget | Fraction of the card |
|---|---|---|
| 1 | 2.9 GB | 1/32 |
| 2 | 5.7 GB | 1/16 - the default when you do not say |
| 4 | 11.4 GB | 1/8 |
| 6 | 17.2 GB | 3/16 - the most one regular account may hold, in one job or across all their running jobs |

**Any count between 1 and 6 is valid**, not just the powers of two. Three slices is a normal thing to ask for, and so is five. A larger ask is clamped to 6 with a message ([section 5](#5-limits-that-apply-to-you)).

**Everyone shares the same 32 slices**, so the people you queue behind are members of all three groups. When the slices you ask for are not free, the job waits for them rather than starting smaller.

## 4. Partitions and Time Limits

**interactive** is for debugging, notebooks, and streamed GUI sessions: 8 hour maximum, 1 hour if you do not say. A GPU session on this partition whose time limit is over 3 hours carries a measured plan ([section 23](#23-the-gpu-plan-gate)).

**batch** is the default and is for normal runs: 3 day maximum, 4 hours if you do not say.

**long** is for multi-week training, data generation, and evaluation: 28 day maximum, 7 days if you do not say.

**Pick the shortest partition that fits.** Interactive jobs have the highest priority and can preempt longer ones, which is exactly why interactive is not the place to park a training run. Every `long` job is also reviewed before it starts (see [section 6](#6-the-approval-gate)), because a 28-day allocation sized wrongly is 28 days of waste.

## 5. Limits That Apply to You

**Two numbers matter: 6 slices per job, and 6 slices across all your running jobs.** On every member partition (`interactive`, `batch`, `long`) a job may ask for up to 6 slices, and it gets them as soon as they are free: the guarantee equals the ceiling, so there is no burst condition, no `--time` requirement and no approval step between you and your 6. Your running jobs together may hold at most 6 slices across all partitions, whether that is one job of 6, two of 3, or six of 1. A job that would take you past 6 waits in the queue (`QOSMaxGRESPerUser`) until one of your own jobs finishes; it is not refused. Above 6 is a named, expiring grant from the admin ([section 12](#12-asking-for-more-than-your-ceiling)). The default when you do not name a count is 2 slices.

**The elastic burst no longer applies to member jobs.** It used to lend slices above a smaller guaranteed floor when the card was quiet; with the guarantee raised to the ceiling there is nothing left for it to lend.

**Over-asking is corrected, not punished.** A request above 6 slices is clamped to 6 at submission with a message saying so, and the job still runs. It is not rejected.

**Whole GPUs:** none on the shared team GPU. Member jobs cannot hold a whole card there; slices are the only path (see [section 12](#12-asking-for-more-than-your-ceiling)). The one way to hold a whole card is a GPU pass for the administrative RTX PRO 6000, which leaves this ceiling of 6 on the team GPU unchanged ([section 24](#24-borrowing-the-admin-card-with-a-gpu-pass)).

**See what you can have right now** with `jwst-submit --status`, which prints the mode in force, the live pool, your holdings, and the policy on each partition. Its first line reads `GPU mode: shard (one shared card published as 32 slices)`, and the policy line reads `Policy on batch: 6 guaranteed, 6 maximum, 6 concurrent`.

**A job of hours carries a sizing record.** Before you submit anything that will hold the GPU for longer than the long-run threshold, size it from a measurement: `jwst-gpu-preflight record` writes the record, `probe` samples the device, `verdict` applies the floors. The procedure is section 13 of the GPU parallelism guide and the `gpu-job-sizing` skill in your agent skills directory; a guessed worker count, batch, or token cap is the reason this rule exists.

**The QoS tables carry the member limits as `gres/shard:user` entries** (`gres/gpu:user` is held at zero so a whole-card request cannot slip past the slice path). `sacctmgr show qos` is the authoritative list.

## 6. The Approval Gate

Small requests start immediately. Larger or unusual ones are reviewed first, by an automated reviewer, before they run.

**Nothing is ever killed to make this work.** The whole point of reviewing at submission is that jobs do not have to be terminated later. A reviewed job waits a few minutes; it does not die.

**These go straight through, with no review and no delay:**

- 2 slices or fewer, and
- 8 CPUs or fewer, and
- 32 GB of RAM or less, and
- 8 hours or less, and
- on `interactive` or `batch`.

That envelope covers the great majority of real work, including every notebook profile you can pick in JupyterHub.

**An elastic burst (shard mode only) is never reviewed for its size.** The slices were granted a moment earlier out of capacity that had just been measured as spare, and the job is time-boxed, so there is nothing for a reviewer to weigh: holding it would stall exactly the work the burst exists to unblock. The rest of the job is still judged normally, so a burst with 64 cores or an open strike against your name can still be held.

**Anything else outside the envelope is held for review.** Most commonly: more than 8 cores, more than 32 GB, or the `long` partition.

**What a held job looks like.** You get a message at submit time saying the job is queued for approval and why. The job is `PENDING`, it **keeps its place in the queue**, and it starts on its own once approved.

**Do not resubmit it.** A second copy does not get reviewed faster; it just takes a slot from someone else. Verdicts normally land within a few minutes, and never take more than 15 minutes: if the reviewer cannot be reached in that time the job is released automatically, trimmed to the envelope above, so a review outage can never stop your work.

**The four possible outcomes:**

| Verdict | What happens to your job |
|---|---|
| Approved | Released and runs exactly as you asked. |
| Right-sized | Released with a smaller allocation, and told what changed and why. This is the common one for an oversized ask, and it is why nothing gets killed: your job runs smaller instead of not running. |
| Deferred | Stays queued for a stated number of minutes, then asked again. Used when the card is too hot or people are already waiting on resources. |
| Blocked | Cancelled, with a plain reason and what to do instead. Reserved for work that is not JWST-Inspect work, or a request that cannot be made safe by shrinking. |

**What the reviewer is looking at:** your roster team, the script and command, the working directory and git remote, the resources you asked for against the ceiling, your own last 14 days of requested-versus-used, and the state of the card right now. Requests that match your team's deliverable and your own history are approved.

**A history of large VRAM overruns shrinks your envelope.** If you have repeatedly taken far more GPU memory than your slices bought, your instant-approval limit drops to 1 slice and 4 CPUs for a week, so more of your jobs get a look. Taking VRAM you did not reserve is what makes other people's jobs fail to allocate, so it is treated as the more serious signal.

**Idle CPU is measured only on the cores you actually asked for.** The first 8 cores are the free allowance every profile hands out, so leaving those idle costs you nothing: you never chose them. What counts is cores you raised the request to get and then did not use, and it takes a sustained pattern of it (several jobs and a real number of wasted core-hours, not a bad-looking percentage on a couple of short sessions) before your envelope moves. Corrected on 2026-08-14, when the old rule was found to be charging people for the notebook defaults the hub had picked for them.

**Right now the gate is in observe mode.** It records the decision it would have made and holds nothing at all. You will be told before it starts enforcing.

## 7. Sizing a Request

**Ask for what your job actually needs**, not for the ceiling. A two-slice job starts sooner than a four-slice job, it goes through without review, and it leaves room for your teammates. The people an oversized request crowds out are your own teammates and the other two groups: 16 slices held by one job is half the card, and everyone else waits on the remaining half.

**Start from memory.** Divide the VRAM your workload needs by 2.9 GB and round up, or let `jwst-submit --vram 8G` do it. If you do not know yet, run once and read the number back from `sacct` or the resource dashboard.

**Size your cores and memory too, not just slices.** This is where nearly all the measured waste is: 8 cores and 32 GB is the review-free envelope, and most jobs that ask for 24 cores use two. The reviewer will right-size an over-asking job, but a job you sized honestly never waits for review at all.

**A default whole-GPU request becomes 2 slices.** That is 5.7 GB, which covers most notebooks and a lot of inference. If your job needs more, say so explicitly.

**Ask for more when you measure that you need more.** Being over your budget is what makes other people's jobs fail to allocate memory, so raising your slice count is the correct response, not something to avoid.

**Examples:**

```bash
sbatch --gres=shard:2 job.sbatch                  # 5.7 GB, no review
sbatch --gres=shard:6 job.sbatch                  # 17.2 GB
srun -p interactive --gres=shard:2 --pty bash     # 5.7 GB, interactive
jwst-submit --vram 8G sbatch train.sbatch         # ask in GB, it picks the slices
```

## 8. Letting jwst-submit Size It for You

Slurm cannot shrink a request after you submit it, so a job asking for more than is free waits for the full amount. `jwst-submit` reads the mode the team card runs in, looks at the shared card's free slices, and picks a slice count inside a range you give it. It emits `--gres=shard:N` for you; the slice budget it quotes is the card's (`GPU_SHARD_BUDGET_MIB`), and a `--min` above the per-job ceiling is refused at submit rather than queued forever.

**See what is free:**

```bash
jwst-submit --status
```

The first line names the mode, `GPU mode: shard (one shared card published as 32 slices)`, followed by the free slices, your holdings, the policy on the partition, and the reminder that a GPU job on `batch`, `long` and `admin` carries a measured plan, as does an interactive GPU job whose time limit is over 3 hours.

**Submit inside a range:**

```bash
jwst-submit --min 1 --max 6 sbatch job.sbatch
jwst-submit --min 1 --max 6 srun -p interactive --pty bash
jwst-submit --vram 8G sbatch job.sbatch
```

**What it does:** it takes the largest count that fits your `--max` or `--vram`, the per-job ceiling, your remaining personal allowance, and what is free right now, and it prints which of those was the binding limit. If even `--min` is not available it submits at `--min` and the job queues.

**Use `--min 1`** when you would rather start small immediately than wait for a big allocation.

**Do not pass `--gres` yourself** when using `jwst-submit`; it sets that flag and will stop if you also set it.

**On `batch`, `long` and `admin`, your measured plan sets the count.** The scheduler accepts a GPU job there only at the slice count its plan sizes ([section 23](#23-the-gpu-plan-gate)), and it applies the same rule to an interactive GPU job whose time limit is over 3 hours. `jwst-submit` requests exactly that count instead of picking one from free slices. Pass the plan on the command line and leave out `--min`, `--max` and `--vram`; values that disagree with the plan stop it before submission, and so does a GPU job on those partitions, or a long interactive job, with no plan at all:

```bash
jwst-submit sbatch -p batch --comment="$(jwst-gpu-plan comment plan.json)" job.sbatch
```

- **Utilization is watched.** A GPU job that drives its allocation at less than half for an extended period after warm-up, with neither busy nor idle phases, is reported to the administrator with the fix; phase-alternating work and warm-up are not. The sizing preflight (`jwst-gpu-preflight`) is how to avoid that report: measure on a probe, sweep the worker or batch knob, submit at the operating point.

## 9. JupyterHub Profiles

Notebook servers are Slurm jobs too, so the profile you pick is a slice request. Smaller profiles start sooner.

The form asks for four things: the partition, the GPU slices, the CPUs, and the memory. **Every one of them defaults to a value inside the review-free envelope, so the notebook you get by pressing Start is never held for review.**

**What you get if you change nothing:** 2 slices (5.7 GB), 4 CPUs, 16 GB of RAM, and 8 hours. That is the same on `interactive` and `batch`. A GPU notebook whose runtime is over 3 hours carries a measured plan ([section 23](#23-the-gpu-plan-gate)), so the 4 hour and 8 hour choices on `interactive` are over that line.

**You can run two notebooks at once.** Notebook 1 is the default server. Hub Home starts notebook 2 as a second Slurm job, so two files can run in parallel. Members stop at two; the administrator may start more.

**The menus only list what the box can spare right now.** Availability is measured from live RAM (`MemAvailable`), CPU load, `nvidia-smi` VRAM and swap, not from Slurm allocations. A reserved-but-idle job does not hide capacity; a process that is already paging does. When swap is in use or the box is overcommitted, large CPU and memory sizes disappear until pressure drops.

**Interactive, up to 8 hours:** up to 6 slices, and CPU-only is offered. Members may pick 2, 4 or 8 CPUs and 8, 16 or 32 GB, and only the sizes that still fit live capacity.

**Batch, up to 3 days:** up to 6 slices, same CPU and memory cap.

**Long, up to 28 days:** up to 6 slices, same CPU and memory cap. Every `long` job is reviewed because of its partition, whatever size you pick (see [section 6](#6-the-approval-gate)).

**CPU and memory stop at the envelope.** 8 CPUs and 32 GB are the member ceiling for a notebook. Going higher used to be a dropdown; it is not any more, because oversized notebook reservations were the measured source of swap and of launch delays while GPU compute sat idle. A training run that needs more belongs in `sbatch`, not in a notebook you leave open.

**Your last allocations are offered first.** The form remembers the recent sizes you actually launched and pre-selects the newest one that still fits. A saved 32 GB choice is hidden while the box can only spare 8 GB.

**Wall clock counts too.** Over 8 hours leaves the envelope, which is why the `batch` default is 8 hours rather than a day. The 1-day and 3-day options are one dropdown away when the work needs them.

**The slice menu goes up to 6, the member ceiling, and only as far as the card has free right now.** It starts at 2. A notebook holds its allocation for its whole wall clock whether or not you are running anything, so pick the count the work needs; a notebook's slices count toward the same 6 as your other running jobs.

**Every option lists its slice count, its VRAM, and its cores and memory** in the menu, and the largest slice count in each tier is exactly that tier's guaranteed limit, so no slice count in the menu can be refused for asking too much.

**The menu offers your group's pool and nothing else.** The three administrative cards do not appear in it, so a profile you can pick is always a profile that can run.

**Notebooks were the worst source of waste in the measurements**, which is why they stop when idle ([section 10](#10-idle-notebooks-are-stopped-automatically)). A notebook is for editing, debugging and visual work; a training run belongs in `batch` or `long` where its allocation is judged once and then left alone.

**Your notebook survives JupyterHub maintenance.** Restarting the hub used to stop every running notebook, which meant any change to it cost everyone their work. It no longer does: your notebook is a Slurm job with its own wall clock, it keeps running while the hub is down, and the hub reattaches to it on the way back up. The browser tab may error for a few seconds during a restart, so reload it. Nothing else about the session changes, including its place in the idle rules below.

**Four things stop a notebook**, and only these four: you click **Stop My Server**, you **Log out** (logout also stops the server and cancels its Slurm job), the idle rules in [section 10](#10-idle-notebooks-are-stopped-automatically) stop it, or it reaches the wall clock of its profile.

**Close notebooks you are done with** (Stop My Server or Log out), or leave them and let the idle rules close them for you.

## 10. Idle Notebooks Are Stopped Automatically

A notebook you walk away from holds its cores, memory and GPU slices for as long as its wall clock allows, which is up to 28 days on the long profile. Two timers stop that, and you are warned in the page before either one fires.

**After 60 minutes with nobody using it, the notebook server stops** and its Slurm allocation goes back to the queue. Anything you have not saved is lost, so save before you walk away.

**After 2 hours in which no cell has run, an idle kernel shuts down on its own** and gives back its GPU memory. Your session stays open and your files are untouched, but the variables in that kernel are gone. This one exists for the case where the tab is still open: it frees the VRAM without taking the session away from you.

**A running cell is never interrupted**, however long it takes and however quiet it is. A training run left overnight is work, not idleness, and neither timer applies while it executes.

**"Nobody using it" means nobody, not nothing on screen.** Typing, clicking, scrolling, saving, running a cell and opening a file all count. A browser tab left open on its own does not: the file browser and kernel list refresh themselves every few seconds, and those refreshes are deliberately not treated as you being there. Leaving the tab open overnight will not hold the GPU.

**You get warnings in the page at 30, 10 and 5 minutes** before whichever deadline comes first, saying which one it is and how long is left. The idle-session warning has a **Keep it running** button that resets the clock. For an idle kernel, running any cell resets it.

**Watching the warning does not keep the session alive.** The countdown reads the clock without touching it, on purpose.

**Ask if 60 minutes does not suit your work.** The timers are settings, not opinions, and they can be changed for a reason.

## 11. The VRAM Budget

**Your budget is your slice count times 2.9 GB.** The whole card is 32 slices, so 32 times that budget is everything there is, shared by every job on it and by the console desktop, which holds a small reserve (`GPU_SHARD_VRAM_RESERVE_MIB`) for the display.

**It is now enforced, not merely documented.** In the shared conda environments (`jwst-base`, `jwst-rl`, `jwst-astro`, `jwst-dt`), PyTorch is capped at your job's budget automatically, the moment CUDA initialises. You do not have to do anything to opt in.

**What that means in practice:** a job that tries to take more than its slices bought gets a `torch.cuda.OutOfMemoryError` inside its own budget instead of quietly taking the card. That is a bug you can fix, by asking for more slices, rather than a teammate's job failing to allocate for reasons they cannot see. This is why the cap exists: one job peaked at **93.7 GB** of the 95.6 GB card when its entitlement was a fraction of that, and every other GPU job on the box suffered for it.

**Find your budget inside any job:**

```bash
jwst-gpu-budget
eval "$(jwst-gpu-budget --export)"   # sets JWST_GPU_MEM_BUDGET_GB and JWST_GPU_MEM_FRACTION
```

**Outside the shared environments** - your own venv, a container, or anything you built yourself - the cap is not applied for you, so apply it yourself:

```python
import os, torch
torch.cuda.set_per_process_memory_fraction(float(os.environ["JWST_GPU_MEM_FRACTION"]))
```

**Inside a container** the same helper lives at `/data/shared/bin/jwst-gpu-budget`, and Slurm sets `SLURM_SHARDS_ON_NODE` to your slice count either way.

**Sustained overruns change your future submissions.** Nothing is killed and nothing is reclaimed. Instead, a repeated pattern of taking far more VRAM than you reserved shrinks your instant-approval envelope for a week, so more of your jobs pass through review. The fix is the same as it always was: ask for the slices you need.

## 12. Asking for More Than Your Ceiling

**A job that needs more than the member ceiling allows - more than 6 slices in one job or across your running jobs - is a window.** Two are member-facing: the `bigslice` window (16 slices for up to 24 hours) and the `wholegpu` window (all 32 slices for up to 12 hours) on the shared card, granted by the admin for a measured need. Larger or longer than that is an administrative-card window. Ask the admin (`apmc5`) with the job, the reason, and how long you need. This is a normal request, not a favour; the week 14-16 crunch is exactly what these windows exist for.

**What a window looks like:** a named, expiring Slurm Policy grant on the administrative RTX PRO 6000 (95.6 GB, whole or in slices), scoped to your account or team. It appears in JupyterHub and `jwst-submit` automatically, supplies its required reservation, and cannot outlive its recorded expiry (see [section 22](#22-team--user-policy)).

**The reviewer may also recommend one.** If a held job clearly needs more than the ceiling allows, that recommendation reaches the admin along with the reason, so the conversation starts without you having to chase it.

**Do not ask for a window to avoid sizing a request.** It occupies administrative capacity for its whole duration.

**For multi-hour or multi-day training, ask for a GPU pass instead.** It lends you the whole administrative RTX PRO 6000 for a day of submissions and the runs you start in it ([section 24](#24-borrowing-the-admin-card-with-a-gpu-pass)).

## 13. Fair Use

**Right-size your requests.** Sizing honestly is what keeps the queue short for everyone and keeps your jobs out of review. The queue you shorten is everyone's: taking 6 slices for a job that needs 2 idles an eighth of the card while three groups wait.

**Release what you are not using.** `scancel <jobid>` on a finished interactive session, and close idle notebooks. You do not have to remember: an interactive GPU allocation that does no real work is taken back (see [section 18](#18-idle-allocations-are-reclaimed)). Leftover host processes without a Slurm job are still reset after 60 minutes (see [section 16](#16-leftover-host-processes)).

**Idle allocations are reclaimed, not only flagged.** A job holding slices without using them is cancelled after a measured idle window, and a pattern of it still shows up in the review of your next large request.

**Usage is measured in GPU-hours.** A slice-hour charges at its real fraction of the pool it came from, and the weekly report shows requested against used per person, per team.

**Fair-share is proportional.** Slices charge your team's priority at their real fraction, so asking for less genuinely improves your future queue position.

## 14. When a Job Will Not Start

Run `squeue -j <jobid> -o '%i %T %r'` and read the reason.

**JobHeldUser, right after you submitted, with an approval message** means the job is waiting for a verdict from the approval gate. Leave it alone; it keeps its queue place and starts by itself. See [section 6](#6-the-approval-gate).

**Resources** means the slices are not free yet. Check `jwst-submit --status` and consider asking for fewer.

**QOSMaxGRESPerUser** means your running jobs already hold 6 slices between them. The job waits and starts by itself when one of your own jobs finishes, or cancel one to start it sooner.

**A conversion message at submit** reads *"whole-GPU request converted to N slices of the shared team GPU"* for a `--gres=gpu:1` script. It is a confirmation, not an error; edit the script to say `--gres=shard:N` when convenient. A burst message names the QoS and the wall clock it is bounded by.

**A clamp message at submit** means you asked for more than 6 slices in one job and the request was resized to 6, so the job still ran. It is a notice, not an error; ask for 6 or fewer, or ask the admin for a window ([section 12](#12-asking-for-more-than-your-ceiling)).

**"GPU pass window ... stopped accepting new jobs"** means your pass window's day of submissions is over. Jobs you already submitted keep running; a new window needs a new pass ([section 24](#24-borrowing-the-admin-card-with-a-gpu-pass)).

**Invalid generic resource (gres) specification** with a message about administrative resources means the job asked for one of the administrative cards. The message names which one: `admin` is the second RTX PRO 6000, `l4` and `a2` are the two smaller cards. Switch to `--gres=shard:N`, which is always the shared team GPU.

**Priority** means other jobs are ahead of you. Fair-share catches up; a smaller request usually backfills sooner.

**`CUDA_ERROR_NO_DEVICE`, "no CUDA-capable device is detected", or a permission error opening `/dev/nvidiactl`, in a terminal or your IDE** is not a broken driver. GPU access is only granted inside a Slurm job now. Run `jwst-gpucheck`, which will say so in plain language, then ask for an allocation:

```bash
srun -p interactive --gres=shard:2 --pty bash    # then your GPU work runs here
```

**Still stuck?** Bring the job id and the output of `squeue -j <jobid> -o '%i %T %r'` to the admin (`apmc5`).

## 15. Command Reference

```bash
jwst-submit --status                          # free slices in your pool and your holdings
jwst-submit --min 1 --max 6 sbatch job.sbatch # submit sized to what is free
jwst-submit --max 6 sbatch job.sbatch         # up to the member ceiling
jwst-submit --vram 8G sbatch job.sbatch       # ask in gigabytes, not slices
jwst-gpu-budget                               # this job's VRAM budget and torch fraction
jwst-gpucheck                                 # can I see the GPU, and if not, why not
sbatch --gres=shard:2 job.sbatch              # ask for 2 slices directly
srun -p interactive --gres=shard:2 --pty bash # 2 slices, interactive shell
squeue -u $USER -o '%i %j %b %T %M %R'        # your jobs, what they hold, why they wait
squeue -a -o '%i %u %b %T'                    # everyone's jobs and slice holdings
scancel <jobid>                               # release an allocation
sinfo -o '%P %l %G'                           # partitions, time limits, slices published
sacct -j <jobid> -o JobID,State,AllocTRES%40  # what a finished job actually held
jwst-vscode alloc                             # hold a job for laptop VS Code / Cursor
jwst-vscode config                            # print the laptop SSH host jwst-ws-code
jwst-vscode release                           # free that allocation
jwst-gpu-unlock                               # redeem a GPU pass for the admin RTX PRO 6000
jwst-gpu-unlock --status                      # your pass, your window, live use of the card
jwst-submit --status --pool admin             # slices you hold under your pass window
```

## 16. Leftover Host Processes

**Host compute without a Slurm job is leftover, and leftover is reset.** A VS Code or Cursor remote server, a Jupyter kernel started outside JupyterHub, and an SSH or desktop session that has had no interactive activity for 60 minutes are stopped. The processes that linger after you close the window are the ones that fill swap while RAM and the team GPU still look free. SFTP and WinSCP file-transfer sessions are not leftover and stay connected.

**An open laptop is not activity.** File-watcher traffic, language-server wakeups, and an automatic reconnect from VS Code or Cursor do not reset the clock. Typing in a real terminal, a connected remote desktop, or leftover CPU work that is not an editor server does.

**A running Slurm job is the entitlement.** JupyterHub counts. While you have one, a leftover editor on the login session is not reset and a hold will not bounce your reconnect. That editor still has no GPU: the devices stay closed to the login session. Put GPU work in `srun` / `sbatch`, or put the editor itself inside an allocation (section 17).

**After the reset, the leftover editor server is not allowed to come back for 60 minutes** unless you have a running Slurm job. SSH login still works. You can submit a job immediately. Reopening the remote window from your computer during the hold is refused by stopping the server again.

**Work inside Slurm.** JupyterHub already does this for you. For a shell, start an allocation first. For a laptop editor that should hold the allocation, use `jwst-vscode` (section 17):

```bash
srun -p interactive --gres=shard:2 --pty bash
jwst-vscode alloc
```

**Linger essentials stay.** The user systemd instance that Slurm container jobs need is not touched. Scheduled job processes are not touched. The administrator is not a subject of this rule.

**A disconnected remote desktop is the same 60-minute window.** Closing the RDP client leaves the GNOME session running; if nobody reconnects for an hour, that session is terminated.

**A notice is written to `~/.jwst-host-reap-notice`** when leftover processes are stopped, with the reason and the command to allocate.

## 17. Laptop VS Code and Cursor

**The disconnection is not a broken SSH link.** Remote-SSH starts `vscode-server` (or `cursor-server`) on the workstation under your login session, as `sshd: you@notty`. That process is leftover host use. After an hour with no Slurm job the leftover reaper stops it and terminates the notty session, which the laptop reports as an SSH drop. Reconnect without a job is refused for another hour.

**Do not point the editor at a bare login and expect a GPU.** `srun` in an integrated terminal schedules that one shell. The editor server stays in `user.slice`, still has no device access, and is still leftover.

**Two supported ways to use a laptop editor on this box:**

- **Stay connected next to work you already have.** Start JupyterHub or `srun` first, then Remote-SSH to host `jwst-ws`. The leftover reaper leaves the editor alone while that job runs. GPU commands still go through `srun` / `sbatch` in a terminal. This is enough when the editor is only editing.
- **Make the editor the allocation.** This is the path when the session itself needs slices. From a normal SSH (`jwst-ws`, not the editor host):

```bash
jwst-vscode alloc
```

Every starting point (JupyterHub only, shell only, editor already on `jwst-ws`, attach a running hub or `srun` job, reconnect after a drop) is a separate recipe in `/data/shared/student_README.md` section 6.1. A kernel name is a conda environment, not a job.

`jwst-ws-code` is an SSH Host alias, not a DNS name. It uses port 2224, where the workstation runs every command inside the allocation. On the workstation `ssh jwst-ws-code` is already defined. On the laptop, keep the `jwst-ws` block and replace only the `jwst-ws-code` block (especially one with `RemoteCommand`) with the block from `jwst-vscode config`, then connect VS Code or Cursor to host `jwst-ws-code` (not `jwst-ws`). Do not set `RemoteCommand`; that is what made the editor fail. `jwst-ws` stays on port 22. The remote server starts as a Slurm step, so terminals inherit `CUDA_VISIBLE_DEVICES` and the leftover reaper never classifies it as leftover.

**Laptop SSH keepalives belong in `~/.ssh/config`.** `ServerAliveInterval 30` and `ServerAliveCountMax 12` keep a quiet Tailscale path from looking dead. The workstation already probes the client; the laptop must probe the workstation too.

**VS Code / Cursor setting that must be on** (User settings on the laptop, not on the remote): `remote.SSH.useLocalServer` true. A leftover `RemoteCommand` line in `~/.ssh/config` will make the editor fail with "Could not establish connection".

**Allocate before the first editor connect.** `jwst-ws-code` will submit a job if none exists, but a queued job can outlive the editor's connect window. `jwst-vscode alloc` from a normal SSH waits until RUNNING and prints the host to open.

**The default allocation is the review-free interactive envelope:** 2 slices, 4 CPUs, 16 GB, 4 hours. Four hours is over the GPU plan line, so that allocation carries a measured plan ([section 23](#23-the-gpu-plan-gate)) or the time is set to 3 hours or less. Override with `--shards=N`, `--cpu` (no GPU), `--time=H:M:S`, `--partition=NAME`, or the matching `JWST_VSCODE_*` env knobs. Interactive holds up to 6 slices, like every member partition. `--attach` reuses any running job (a JupyterHub server counts) instead of submitting a second one. It does not enlarge that job.

**Release the allocation when you close the laptop.** `jwst-vscode release` or `scancel` the job. If you do not, section 18 takes the slices back after an hour of no real work. Editor typing does not count as work.

```bash
jwst-vscode                  # status plus the laptop SSH config
jwst-vscode alloc            # start or reuse the vscode job
jwst-vscode alloc --attach   # reuse JupyterHub / an existing job
jwst-vscode config           # print Host jwst-ws-code
jwst-vscode status           # the job, if any
jwst-vscode release          # cancel it
```

## 18. Idle Allocations Are Reclaimed

**An 8-hour reservation that did 30 minutes of work is waste.** The leftover-host reaper cannot see that job, and asking people to remember `scancel` does not work. Interactive GPU allocations are therefore watched for real use, and unused slices go back to the queue.

**Use is measured, not assumed.** Qualifying activity is GPU SM on the job's own processes, or CPU from a non-editor process in the job cgroup. A VS Code or Cursor remote server, language servers, file watchers, `sleep infinity`, and an idle shell do not count. A training run, a render, Isaac Sim, or a Python process that is actually working does.

**After 30 minutes with no qualifying use, a notice is written** to `~/.jwst-idle-reclaim-notice`. After 60 minutes the job is cancelled and the slices are free. Starting real work resets the clock. The first 15 minutes of a job are not judged, so startup is not treated as idle.

**JupyterHub is not this rule.** Notebooks already stop after 60 minutes of no use, and a running cell is never interrupted. See [section 10](#10-idle-notebooks-are-stopped-automatically).

**`batch` and `long` are now included, with a longer window.** They used to be exempt entirely, which meant a multi-day job could hold four slices and use none of them until its wall clock ran out. They are judged on the same evidence as `interactive` but given two hours of no qualifying use instead of one, because a real pipeline legitimately pauses between phases and cancelling one mid-run costs far more than four idle slices for an extra hour.

**A job that is doing work is never touched, on any partition.** The measurement is GPU SM plus non-editor CPU inside the job's own cgroup, so a long download, a slow data load, and a checkpoint write all count as work.

**Nothing is cancelled on a guess.** Before `scancel` the service prints the job state, the slice grant, window CPU, GPU SM, and the work processes it saw. If that probe shows the job is gone, not running, or live, it is left alone.

## 19. How Many Jobs You May Run at Once

**Run as many jobs in parallel as your 6 slices allow.** Each member may hold up to 12 running and 24 queued jobs per QOS, and the slices your running jobs hold together stop at 6. So one job of 6, two of 3, or six single-slice jobs are all fine, and a job that would take you past 6 slices waits for one of yours to finish.

**Why there is a job ceiling at all.** On 2026-09-03 two identical jobs ran side by side for two hours each, with byte-identical command lines and no shard, frame-range, or output argument to divide the work between them. They rendered the same frames into the same directory and raced on the writes. Nothing was violated, and nothing warned anybody, because the scheduler cannot tell duplicated work from parallel work.

**If you are splitting work across jobs, make the split explicit.** Pass a shard index, a frame range, or a distinct output path on the command line. A reader of `squeue` should be able to see that two jobs are doing different things, and so should you three weeks later.

**Per-user CPU and memory ceilings apply too.** 64 CPUs and 128 GB across all your running jobs on each GPU partition, and 32 CPUs and 64 GB in any one job.

## 20. The CPU Lane

**There is a `cpu` partition with no GPU access at all.** Up to 64 CPUs and 192 GB per person, seven days of wall clock, eight concurrent jobs. Every GPU type is set to zero in its QOS, so a GPU request on this partition is refused rather than quietly satisfied.

**Use it, because the CPU on this box is almost entirely idle.** The workstation has 128 hardware threads. On 2026-09-03 it used 36 of the 3,072 core-hours available that day, while CPU-bound work sat in the queue waiting for GPU slices it did not need.

**Work that belongs here.** FITS to VDB conversion, dataset validation and manifest hashing, parquet aggregation, video encode, scene preparation and asset checks before a Replicator run, anything that reads a lot and computes on the CPU.

**Work that does not.** Rendering, training, and inference. If it opens a CUDA context it belongs on a GPU partition, and asking for it here will be denied.

**This is the cheapest way to get your GPU work started sooner.** Every CPU-only step you move off a GPU partition is a slice released for somebody who needs the card, including you.

```
sbatch -p cpu -c 32 --mem 96G my_cpu_step.sh
srun  -p cpu -c 16 --mem 32G --pty bash
```

## 21. Memory, Swap and Disk Limits

**Swap is no longer available to member sessions.** Your login session gets zero swap. A process that reaches its memory ceiling now fails to allocate, or is killed inside its own cgroup, instead of paging the machine out.

**This is deliberate and it is a fair trade.** On 2026-09-03 the box held 7.15 of its 8 GiB of swap for over twelve hours. Not one byte of it belonged to a member: the scheduler's own accounting recorded a 524 KB swap peak for every job from every user across a three-day boot. The pages belonged to long-lived desktop and service processes, and because there was no headroom left, every interaction on the machine had to wait on a disk that was already busy. An honest allocation failure you can see and fix beats a machine that is slow for everyone and tells nobody why.

**If you hit a memory ceiling, ask for more memory rather than working around it.** `--mem` on a job and the JupyterHub profile menu both go higher than the default, and the limits in section 19 are per person, not per job.

**Per-user disk quotas now exist on every filesystem.** 200 GB on `/data`, 100 GB in your home directory, 500 GB on `/data/scratch`. There is also a ceiling on the size of any single file you create.

**These are new, and the previous claim that they existed was wrong.** Two project documents said per-user quotas kept any one person from filling the disk. They did not exist. `/data` reached 0 bytes available on 2026-09-02 and 96% full on 2026-09-03.

**Do not copy a shared tree into your own space.** It is the single most expensive thing you can do to this machine, and it is now measured: a nightly report hashes large files across every tree and names duplicated content with its owner and its size. The first run found 23 GB of recoverable duplication in `/data/scratch` alone, most of it one archive extracted 39 directories deep.

**Work in place, and put large intermediates on `/data/scratch`.** It is 3.6 TB and almost empty. Read shared data from where it already lives rather than making a private copy of it.

**Scratch is not deleted by age.** `/data/scratch` stays until you delete it, and it is held to your quota (500 GB). That is why it is the right place for large intermediates and still the wrong place for anything that belongs in `/data/shared` or git.

## 22. Team & User Policy

**The effective limits can differ by team or user.** Policy resolves from the project default to the Slurm team account and then to a complete user override. The scheduler account, not a folder name or a roster alias, is the group boundary.

**Concurrency is partition-specific, with one ceiling across them.** The CPU lane and GPU lanes may have different running-job, submitted-job, CPU and memory totals. For GPU slices an association-wide ceiling is set: 6 slices across every partition and QoS.

**Read the values that apply now instead of relying on an old number in this document.** `jwst-submit --status` prints the selected pool, guaranteed slices, hard maximum, concurrent allowance and current use. JupyterHub builds its CPU, memory, runtime, pool and slice menus from the same effective projection.

**For members the guarantee equals the maximum.** The guaranteed value is available without measured spare capacity, and it is now the whole of the per-job maximum, so nothing between the two depends on headroom. A temporary reserved-pool grant names its own fixed amount.

**A reserved-pool grant is explicit and temporary.** It names the Slurm account or user, pool, slice count, allowed partitions, start, expiry and reason. The scheduler adds its unique per-grant QoS and expiring reservation automatically. The reservation is an `ANY_NODES` policy-license token and takes no CPU or GPU capacity; the QoS carries the exact typed GPU fence. A request outside the window, above the grant, on another partition or past the grant's remaining wall time is refused.

**A policy change never kills a running job.** A tighter policy holds queued jobs that no longer fit and records the reason. If policy later permits one of those jobs, only the hold created by the policy system is released.

**The generated member view is `/data/shared/docs/slurm-policy.json`.** It contains effective limits and grant boundaries but no private audit reasons, helper commands or device UUIDs. The administrator changes policy in the loopback-only Slurm Top Policy tab; members do not edit this file.

## 23. The GPU Plan Gate

**Every GPU workload on `batch`, `long` or `admin` carries a measured plan in its `--comment`, or the scheduler refuses it at submission.** The same plan is required for a GPU job on `interactive`, and for a JupyterHub, editor, or streaming session, when the time limit is over 3 hours. This applies to every account, the administrator included, and to every AI agent on every tool (Claude Code, Codex, Gemini CLI, Cursor, Copilot, Antigravity), because the check runs inside the scheduler, the one point every submission passes through. It exists because GPU jobs kept arriving with one worker on an idle card: a measured case on 2026-09-24 ran 28 independent render launches one at a time, each launch spending 33 to 50 seconds of its 280 seconds rendering while the card sat at 12 to 17 percent, which is more than two hours for work that four workers finish in about twenty minutes.

**What is covered.** A job on `batch`, `long` or `admin` whose `--gres` (or `--gpus`) asks for slices or a GPU, whether submitted with `sbatch`, `srun`, `salloc` or `jwst-submit`. A GPU job on `interactive`, and a session whose job name starts with `jhub-`, `vscode`, or `ovstream-`, whose time limit is over 3 hours, is covered the same way. `UNLIMITED` counts as over 3 hours.

**What is exempt.** An interactive GPU job, a JupyterHub session, an editor session, or a streaming session whose time limit is 3 hours or less. An interactive job that does not set `--time` is exempt, because that partition's default is 1 hour. The Omniverse seat-pool services, CPU-only jobs, and steps inside a job you already hold (`srun --overlap`) stay exempt at any length.

**The plan.** A small JSON file you fill from your own measurements; `jwst-gpu-plan template` prints one. Every measured number names where it came from.

- **Work units:** `independent_units`, the pieces of work that can run at the same time (launches, frames, episodes, arms, requests, views).
- **Workers:** `workers`, how many run at once.
- **Slices:** `gres_shards`, the slices the job requests.
- **One worker's measurement:** `per_worker_vram_mib` (peak VRAM of one worker), `single_worker_profile.unit_wall_s` (seconds per unit) and `single_worker_profile.gpu_util_pct` (median GPU utilization with one worker, from `jwst-gpu-preflight probe`), each `{"value": ..., "source": "<report or log path>"}`.
- **Expected wall time:** `expected_wall_s`, derived from the units and the measured throughput.
- **Ladder:** for a job expected past 30 minutes, measured points of workers against units per hour, each with its source: three, or as many as there are worker counts that fit in the slices you can hold if that is fewer.
- **Bottleneck:** `none`, or the measured limit (`vram`, `cpu`, `io`, `gpu_saturated`, `ordered_dependency`) with `bottleneck_evidence`, when fewer workers run than would fit.

**What the scheduler checks.** The same rules `jwst-gpu-plan check` applies, re-checked from the comment:

- **Slices match:** the slices the plan sizes equal the slices the job will actually run.
- **VRAM fits:** workers times the measured per-worker VRAM fits the slices at the published per-slice budget (`jwst-gpu-budget`).
- **Slices fit the ceiling:** the plan sizes no more slices than one job can hold (12 for a member).
- **No idle serial work:** with more units than workers and one measured worker below 70 percent GPU utilization, the job runs as many workers as fit before saturation, unless a measured bottleneck is named. That number is capped at the workers whose measured VRAM fits in the slices one job can hold, so the gate never asks for an allocation you cannot be granted.
- **No unmeasured long runs:** a job expected past 30 minutes carries a ladder and runs its best point (within 90 percent of the best measured throughput). The ladder needs three points, or one per worker count that fits if fewer fit; a worker that fills the ceiling by itself needs no ladder.
- **Small jobs are left alone:** when one worker would finish every unit within 30 minutes (units times seconds per unit), neither the worker rule nor the ladder applies, so a short job runs one worker on the slices it needs.
- **Workers are real:** workers are at least one and never exceed the independent units.

**How to submit.**

```
jwst-gpu-plan template > plan.json          # fill it from your measurement
jwst-gpu-plan check plan.json               # the same verdict the scheduler gives, in seconds
sbatch --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)" job.sbatch
```

A script can carry the line itself with `#SBATCH --comment=...`. Request slices explicitly with `--gres=shard:N`; a whole-GPU request is converted to slices, and the plan must size what actually runs.

**How to measure first.** Measure on the same code path, on a bounded slice of the work, before the real job:

- **Interactive:** open `srun -p interactive --gres=shard:4 --pty bash` (the default 1 hour needs no plan) and run one worker on a few units. A session whose time limit is over 3 hours carries the plan.
- **Or a short measurement job:** a batch job whose plan has `independent_units` equal to `workers`, an expected wall under 30 minutes, and a utilization field that names this job as the measurement. It passes the gate because nothing in it runs serially.
- **Read the numbers:** seconds per unit and peak VRAM from the worker's own report or log, GPU utilization from `jwst-gpu-preflight probe` sampled while it runs.
- **Ladder:** for a long job, repeat the measurement at two or three worker counts and record units per hour at each.

**When it refuses.** The message names every failed check and how to fix it. Nothing is queued; fix the plan and submit again. A refusal costs seconds; a serial job on an idle card costs hours.

**Knobs.** The thresholds live in `/etc/slurm/jwst_gpu_plan.conf` (mode, gated partitions, the 3-hour interactive threshold `GPU_PLAN_INTERACTIVE_AFTER_S`, exemptions, the 70 percent utilization floor, the 30-minute ladder threshold, three ladder points, the 90 percent best-point rule, the 30-minute small-job window) and are read on every submission; `jwst-gpu-plan` reads the same values from its `GPU_PLAN_*` environment knobs. The rule is also section 21 of the agent standard every tool reads.

## 24. Borrowing the Admin Card With a GPU Pass

**A GPU pass lends you the whole administrative RTX PRO 6000 (95.6 GB, all 32 of its slices) for long training such as behavior cloning or PPO.** It is meant for runs of many hours or days that need a whole card, not for work that fits in your 6 slices of the shared team GPU, which stay yours and unchanged while you hold a pass.

**Getting a pass.** Ask the administrator (`apmc5`) with the run you plan and how long it takes. You receive a pass that looks like `ABC123-XXXXX-XXXXX-XXXXX-XXXXX`. It is single use, it works only for your own account, and it expires if you have not used it within a week.

**Keep it to yourself.** A pass typed in by anyone other than the member it was issued to is refused and revoked on the spot, and the administrator is told. Repeated wrong passes lock you out of redeeming for an hour.

**Opening your window.** Run `jwst-gpu-unlock` on the workstation (an SSH or JupyterHub terminal) and paste the pass at the prompt. It prints your window: the card, the partitions (`interactive`, `batch`, `long`), the time until which new jobs are accepted, and the latest time a run may continue to. The same notice is saved in `~/.jwst-gpu-pass-notice`.

**Only one window is open at a time, and it is exclusive.** If another member holds the card, or administrative work is running on it, redemption is refused with the reason and your pass stays valid, so try again later. While your window is open, new administrative work on the card waits for you; nothing of yours is preempted by it.

**Submitting.** Ask for the admin card's slices with `--gres=shard:admin:N` (up to 32) and always give an explicit `--time`. Jobs on `batch` and `long` still carry a measured plan ([section 23](#23-the-gpu-plan-gate)), whose slice ceiling becomes 32 under your window. Measure first on `interactive` at or under 3 hours, which needs no plan:

```bash
srun -p interactive --gres=shard:admin:32 -t 2:00:00 --pty bash   # measure first
sbatch -p long --gres=shard:admin:32 -t 5-00:00:00 \
  --comment="$(jwst-gpu-plan comment plan.json)" train_ppo.sbatch # the long run
```

**One day to submit, and your run may take as long as it needs.** New jobs are accepted for one day from the moment you redeem the pass. A job accepted inside that day runs to its own `--time`, even when that is many days later, as long as it ends by the run limit printed when you redeemed (the `long` partition maximum, counted from redemption). After the day ends, new submissions are refused with a message; the jobs you already submitted are not touched.

**Use the card or it goes back.** The idle clock starts when you redeem the pass. If the card does no GPU work for an hour (no running job of yours on it, or GPU utilization below 5 percent), it is returned to the administrator: your window closes, your jobs on the card are cancelled, and you cannot submit to it again with that pass. You get a warning in `~/.jwst-gpu-pass-notice` at 30 minutes. So start your work within the hour after redeeming, and keep data loading and evaluation phases short or overlapped with GPU work.

**Low utilization is reported, not punished.** If your jobs keep the card's median utilization below 50 percent, you and the administrator get a notice at 30 and 60 minutes and then hourly. Nothing is cancelled for it, but it is a sign the run would go faster with more workers or a larger batch, and the administrator may ask about it.

**Checking your window.** `jwst-gpu-unlock --status` shows your window, its time left, and the card's live utilization, VRAM, and idle clock; `jwst-submit --status --pool admin` shows the slices you hold under it.

**Everything on the card is recorded while your window is open.** The administrator keeps a ledger of the window: each job's script, command, working directory, and accounting record, and samples every 15 seconds of the card's utilization, memory, power, and the processes using it. It is how the window is judged and how a run's numbers are later cited.

**When the window ends.** It ends when your day of submissions is over and your last job finishes, when the card goes idle for an hour, or when the administrator releases it. Any administrative work that waited for you starts then.
