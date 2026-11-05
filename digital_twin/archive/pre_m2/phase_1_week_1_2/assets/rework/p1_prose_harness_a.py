#!/usr/bin/env python3
"""Prose pass over section 5.1 to 5.3: seeds, figure style, hashing and subprocesses, telemetry sampler."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    # ---------------------------------------------------------------- 5.1 seeds, logger, registry
    (35,
     "# Seed every RNG in use, wire the file logger, start the compute telemetry sampler, and open the master progress bar; torch is deliberately unused in Phase 1 so only python, numpy, and cupy are seeded.",
     "# Seed every RNG in use, wire the file logger, start the telemetry sampler, and open the master progress bar.\n"
     "# Phase 1 uses no torch, so python, numpy and cupy are the three that need seeding."),
    (35,
     "# File logger records everything; cell 5.8 mirrors the same records into the executing cell's output (LIVE_ECHO) so every long step narrates live, while the file stays the durable copy.",
     "# The file logger records everything. Section 5.8 mirrors the same records into the executing cell's output so\n"
     "# every long step narrates live, and the file stays the durable copy."),
    (35,
     "# Artifact registry: every file this run writes gets a row with producer step, source hashes, the parameter hash, and its creation timestamp; the registry is the manifest's source of truth and the deliverable gate validates freshness and provenance from it, never bare path existence.",
     "# Artifact registry: every file this run writes gets a row carrying its producer step, source hashes, the\n"
     "# parameter hash and its creation time. The registry is the manifest's source of truth, and the deliverable\n"
     "# gate reads freshness and provenance from it rather than from path existence."),
    (37,
     "# The style is data rather than a call sequence, and it is hashed: every figure sidecar carries the hash of the\n"
     "# style that produced it, so a figure made under a different style is identifiable as such instead of merely\n"
     "# looking different. Constrained layout replaces the per-figure tight_layout calls the previous revision sprinkled\n"
     "# around; it is the layout engine that understands suptitles, figure legends and colourbars, which is what the\n"
     "# sensor mosaic's internal whitespace and the provenance graph's clipped legend were.",
     "# The style is data rather than a call sequence, and it is hashed: every figure sidecar carries the hash of the\n"
     "# style that produced it, so a figure drawn under a different style is identifiable as such. Constrained\n"
     "# layout is used throughout, since it understands suptitles, figure legends and colorbars."),

    # ---------------------------------------------------------------- 5.2 hashing and contained subprocesses
    (39,
     "# Kit writes its diagnostics to stdout, and every contained step's stdout arrives here, so this is the one place\n"
     "# that sees every record any launch of this run emitted. Counting them here rather than inside each step is what\n"
     "# lets the clean-start bar in section 9.8 cover launches that fail before their own reporting code runs, and what\n"
     "# lets it cover the external render tool, whose Kit process this notebook does not configure.",
     "# Kit writes its diagnostics to stdout and every contained step's stdout arrives here, so this is the one place\n"
     "# that sees every record any launch emitted. Counting them here lets the clean-start bar in section 9.8 cover\n"
     "# launches that fail before their own reporting runs, and the external tool this notebook cannot configure."),
    (39,
     "    # Anywhere in the line, not only at its start: a child's stderr reaches this scanner through Kit's own\n"
     "    # logger, which prefixes every line with a timestamp, a severity and `[py stderr]:`. Matching only the\n"
     "    # start counted a five-line traceback as five unattributed error records and let the ceiling on\n"
     "    # tracebacks, which is zero, pass a launch that had crashed.",
     "    # Matched anywhere in the line, not only at its start: a child's stderr arrives through Kit's own logger,\n"
     "    # which prefixes every line with a timestamp, a severity and `[py stderr]:`, so an anchored match reads one\n"
     "    # traceback as several unattributed records and lets the zero-traceback ceiling pass a crash."),
    (39,
     "        # The last attempt of each step, and only it. A donor that was resumed holds every attempt in the\n"
     "        # journal and one attempt's worth of files, the last, because each attempt overwrote the one before.\n"
     "        # A record from an earlier attempt describes a child whose output is no longer in the tree, so replaying\n"
     "        # it hands the caller one attempt's timings beside another attempt's files: three hours apart, in the\n"
     "        # donor this was found on, which the launch waterfall drew as a three-hour first segment.",
     "        # The last attempt of each step, and only it. A resumed donor holds every attempt in the journal but\n"
     "        # only the last attempt's files, so replaying an earlier record hands the caller one attempt's timings\n"
     "        # beside another attempt's files, which the launch waterfall then draws as hours of phantom latency."),
    (39,
     "                # Whether this child was meant to start the application at all. The clean-start bar is only\n"
     "                # meaningful for one that was: an encoder has no extension set or render settings to choose.\n"
     "                # True by default, so a contained step added later has to say it is not rather than pass the\n"
     "                # bar by never being asked.",
     "                # Whether this child was meant to start the application at all, since the bar is meaningless\n"
     "                # for an encoder with no extension set to choose. True by default, so a step added later must\n"
     "                # say it is not rather than pass the bar by never being asked."),
    (39,
     "    # Saving with a tight bounding box grows the canvas to hold every artist, including one placed far outside\n"
     "    # its own axes, and matplotlib will keep growing it until Agg refuses at 2**23 pixels a side. That refusal\n"
     "    # arrives as a ValueError from inside the renderer with no mention of the datum that caused it. A figure\n"
     "    # whose artists need many times its own canvas is a plotting error whatever produced it, so it is named\n"
     "    # here, once, for every figure this notebook draws.",
     "    # Saving with a tight bounding box grows the canvas to hold every artist, including one far outside its own\n"
     "    # axes, until Agg refuses at 2**23 pixels a side with a ValueError that names no datum. A figure whose\n"
     "    # artists need many times its own canvas is a plotting error, so it is named here for every figure."),
    (39,
     "# Retired vocabulary and cross-document agreement, checked rather than remembered. Three revisions of this\n"
     "# notebook retired machinery whose words outlived it: synthetic defect controls, a negative-control render set,\n"
     "# a peak-signal-to-noise convergence floor, an end-of-run crossover study, a literal pending frame-mapping\n"
     "# state. Each time, the code changed and sentences describing the old behaviour stayed behind in a report a\n"
     "# reader would reasonably trust. A term on the retired list may still be discussed historically, which is why\n"
     "# the rule is not a ban: the block that mentions it must also say that it is history. Blocks are separated by\n"
     "# blank lines, so a hard-wrapped paragraph is checked as one unit and a dict literal as one unit.",
     "# Retired vocabulary and cross-document agreement, checked rather than remembered, because code that changes\n"
     "# leaves sentences describing the old behaviour behind in reports a reader would reasonably trust. A retired\n"
     "# term may still be discussed as history, so the rule is not a ban: the block mentioning it has to say so."),

    # ---------------------------------------------------------------- 5.3 telemetry sampler
    (41,
     "        # Only the cards this run may place work on, each keeping its NVML index in its column name so the\n"
     "        # per-phase summary and the compute figure still identify a column with a card. NVML enumerates every\n"
     "        # card on the host whatever CUDA_VISIBLE_DEVICES says, so sampling all of them wrote an administrative\n"
     "        # card's memory, power and utilisation into columns the summary then treated as this job's.",
     "        # Only the cards this run may place work on, each keeping its NVML index in its column name so the\n"
     "        # per-phase summary still identifies a column with a card. NVML enumerates every card on the host\n"
     "        # whatever CUDA_VISIBLE_DEVICES says, so sampling all of them puts a co-tenant in this job's columns."),
    (41,
     "        # Membership of this job's cgroup, which is what a contained srun child shares with the kernel and a\n"
     "        # co-tenant does not. The mechanism is the one pid_slurm_step() already uses to attribute the latency\n"
     "        # probe's memory, and the last full run proved it reaches inside the container: every launch in\n"
     "        # render_baseline_sidecar.json carries the job.step its Kit process was found in.\n"
     "        #\n"
     "        # Outside an allocation there is no such cgroup: the notebook's steps become standalone jobs of their\n"
     "        # own and share nothing with the kernel but a user id, which is not evidence of anything on a\n"
     "        # workstation this user also has a desktop session on. That case is recorded as the narrower scope it\n"
     "        # is rather than guessed at, and the closing assertion in 13.3 is scoped to match.",
     "        # Membership of this job's cgroup, which is what a contained srun child shares with the kernel and a\n"
     "        # co-tenant does not. It reaches inside the container: every launch in render_baseline_sidecar.json\n"
     "        # carries the job.step its Kit process was found in.\n"
     "\n"
     "        # Outside an allocation there is no such cgroup. The steps become standalone jobs sharing only a user\n"
     "        # id with the kernel, which is no evidence on a workstation with a desktop session, so that case is\n"
     "        # recorded as the narrower scope it is and the closing assertion in 13.3 is scoped to match."),
    (41,
     "        # One sample, taken after the name changes, so a phase shorter than the sampling interval still has a\n"
     "        # row and no pair of rows is taken microseconds apart. The previous form took one under each name at\n"
     "        # every transition, which put two samples of phantom time into every phase's wall clock and divided a\n"
     "        # near-zero byte delta by a near-zero interval to produce the rate columns.",
     "        # One sample, taken after the name changes, so a phase shorter than the sampling interval still has a\n"
     "        # row and no pair of rows is taken microseconds apart. Sampling under both names at a transition adds\n"
     "        # phantom time to every phase and divides a near-zero byte delta by a near-zero interval."),
    (41,
     "        # Both forms of every moved-bytes column: the rate, which is what a time series is drawn from, and the\n"
     "        # absolute delta, which is what a total is summed from. A per-phase total built by averaging rates and\n"
     "        # multiplying by the nominal interval is only correct when every sample spans exactly that interval,\n"
     "        # and the transition samples do not.",
     "        # Both forms of every moved-bytes column: the rate, which a time series is drawn from, and the absolute\n"
     "        # delta, which a total is summed from. Averaging rates and multiplying by the nominal interval is only\n"
     "        # correct when every sample spans exactly that interval, and the transition samples do not."),
]

DOCSTRINGS = [
    (35, "sha256_cached", "Return the sha256 of a file, cached on path, size and mtime so provenance lookups reread nothing."),
    (35, "record_artifact", "Register one written artifact with its producer, sources, parameter hash and attempt number."),
    (35, "atomic_write_text", "Write text through a temp file and register the artifact when it lands inside the run tree."),
    (35, "author_new_layer", "A stage on a new, empty layer at this path, even when this kernel already holds one there."),
    (35, "write_container_script", "Write one script for a contained Kit launch, refusing a name that shadows a standard-library module."),
    (37, "figure_audit", "Score every figure written so far against the publication bar: companion, size, caption, style."),
    (37, "md_table", "One markdown table, so a reader compares rows instead of reading a bullet list."),
    (39, "dry_replay", "Return what the donor's child returned for this label, or stop at the frontier saying why."),
    (39, "child_clock", "When a child started and how long it ran: measured here, or taken from the donor under replay."),
    (39, "run_streamed", "Run a child in its own process group with a hard deadline, streaming stdout and saving partial output."),
    (39, "usd_diagnostic_capture", "Collect the OpenUSD diagnostics raised inside the block, at descriptor level, instead of printing them."),
    (39, "gpu_step_cmd", "Build the srun command for one GPU step, naming the device it may touch rather than inheriting one."),
    (39, "stable_sha256", "Return the sha256 of a dict without its volatile keys, so reviewed content stays comparable."),
    (39, "save_fig", "Save one figure with its caption fields, sidecar, registry row and the companion its kind promises."),
    (39, "retired_term_hits", "Every use of a retired term that reads as a current claim, as source, term and excerpt rows."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
    prose_edit.set_docstrings(DOCSTRINGS)
