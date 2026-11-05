"""Check a completed run against the seven-item exit gate the phase 1 review set before week 3.

The gate is stated in `reviews/full_scientific_review_v4.md` and in section 6 of `digitaltwin_phase1_readme.md`.
Checking it by reading reports one at a time is how a reviewer misses the item that quietly regressed, so it is
a script: each item names the artifact it reads, every failure prints the value it found beside the value it
required, and the exit code is the verdict.

This is deliberately a separate instrument from the run's own `release_gate.json`. That gate answers whether the
run met the acceptance criteria it was written to meet; this one answers whether the six defects the review found
were actually fixed in the artifacts, which is a different question and needs a reader that was not written by
the thing it audits. Item 1 does consult the release gate, because "the run's own gate is open" is one of the
seven conditions rather than the whole of them.

    python3 assets/check_exit_gate.py                      # newest run under runs/
    python3 assets/check_exit_gate.py --run-id <RUN_ID>
    python3 assets/check_exit_gate.py --json               # machine-readable verdict
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

P1_ROOT = Path(__file__).resolve().parent.parent

# The shared team card. Every measurement in a single-profile run must resolve to this one, and nothing may
# report the administrative card as a device it used.
MAXQ_UUID = "GPU-0663d34b-8e26-1cbf-1839-95829593d38c"
ADMIN_UUID = "GPU-6fef62e5-5a2d-df2f-5d7c-322253bec328"

# What a slice is worth is a site knob and it has already changed once under a run: the same card was
# republished from 16 slices to 32 on 2026-08-10, halving the memory behind every slice count written down
# anywhere without a line of this repository changing. So the budget is read from the site file and the slice
# count from the submission script, and the two are multiplied here rather than remembered. A job-scoped peak
# above the job's own allocation is not a tight measurement of a large job, it is a whole-device reading
# wearing a job-scoped column name.
SHARD_ENV = Path("/data/shared/project/gpu-shard.env")


def shard_budget_gb(run: Path) -> tuple[float, str]:
    """The GiB the run held, and where that number came from.

    The run's own allocation record is preferred over re-deriving it, because the site file and the submission
    script both describe today and the question is what this run was allocated when it ran. Re-derivation is
    the fallback for a run recorded before the record carried the numbers.
    """
    record = run / "outputs" / "reports" / "gpu_allocation.json"
    if record.exists():
        held = json.loads(record.read_text())
        slices, slice_mib = held.get("team_shards_requested"), held.get("site_slice_budget_mib")
        if slices and slice_mib:
            return slices * slice_mib / 1024, f"{slices} slice(s) of {slice_mib} MiB, from the run's own record"
    site = dict(line.split("=", 1) for line in SHARD_ENV.read_text().splitlines()
                if "=" in line and not line.lstrip().startswith("#"))
    slice_mib = int(site["GPU_SHARD_BUDGET_MIB"])
    slices = int(re.search(r"--gres=shard:user:(\d+)", (run.parents[1] / "run_full.sbatch").read_text()).group(1))
    return slices * slice_mib / 1024, (
        f"{slices} slice(s) of {slice_mib} MiB, derived from the submission script and today's site file because "
        "the run recorded no allocation of its own")


@dataclass
class Result:
    item: str
    title: str
    ok: bool = True
    notes: list = field(default_factory=list)
    failures: list = field(default_factory=list)

    def require(self, condition, failure, note=None):
        if condition:
            if note:
                self.notes.append(note)
        else:
            self.ok = False
            self.failures.append(failure)
        return condition


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return {"__unreadable__": str(exc)}


def load_csv(path: Path):
    if not path.exists():
        return None
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def item_1_release_gate(reports: Path, run: Path) -> Result:
    r = Result("1", "the run's own gate is open and its accounting is terminal")
    gate = load_json(reports / "release_gate.json")
    if not r.require(gate, f"missing {reports / 'release_gate.json'}"):
        return r
    r.require(gate.get("release_ready") is True,
              f"release_ready is {gate.get('release_ready')!r}: {gate.get('release_ready_reason', 'no reason recorded')}",
              note=f"release_ready true ({gate.get('release_ready_reason', 'no reason recorded')})")
    rows = gate.get("release_rows") or {}
    blocking = rows.get("blocking") or []
    r.require(not blocking,
              f"{len(blocking)} release-tier row(s) blocking: " +
              "; ".join(f"{row.get('id')} {row.get('status')}" for row in blocking[:6]),
              note=f"{rows.get('total')} release-tier row(s), none blocking ({rows.get('by_status')})")

    states = gate.get("required_states") or []
    open_states = [s for s in states if not s.get("holds")]
    r.require(not open_states,
              f"{len(open_states)} required state(s) do not hold: " +
              "; ".join(f"{s.get('state')} measured {s.get('measured')}" for s in open_states[:6]),
              note=f"{len(states)} required state(s), all holding")

    registry = gate.get("registry") or {}
    coverage = number(registry.get("coverage_at_notebook_exit") or registry.get("coverage"))
    if coverage is not None:
        r.require(coverage >= float(registry.get("floor") or 1.0),
                  f"artifact registry coverage {coverage} is below its floor {registry.get('floor')}",
                  note=f"artifact registry coverage {coverage} over {registry.get('countable_files')} countable file(s)")

    # A batch run must present the record the dependent job writes after the parent leaves the queue; an
    # interactive run has no parent job and the gate says so itself.
    accounting = gate.get("terminal_accounting") or {}
    if accounting.get("required"):
        path = Path(accounting.get("path", ""))
        record = load_json(path)
        if r.require(record, f"terminal accounting is required and {path} is missing"):
            state = record.get("state") or record.get("job_state")
            r.require(state == "COMPLETED", f"terminal accounting state is {state!r}, not COMPLETED",
                      note=f"terminal accounting {state}, exit {record.get('exit_code')}, elapsed {record.get('elapsed')}")
    else:
        r.notes.append("terminal accounting not required (no parent Slurm job recorded)")
    return r


def item_2_one_card(reports: Path, run: Path) -> Result:
    r = Result("2", "every measurement resolves to the shared card and nothing to the administrative one")
    alloc = load_json(reports / "gpu_allocation.json")
    if not r.require(alloc, f"missing {reports / 'gpu_allocation.json'}"):
        return r
    visible = str(alloc.get("cuda_visible_devices", ""))
    r.require(MAXQ_UUID in visible,
              f"cuda_visible_devices is {visible!r}, which does not name the shared card by UUID; an index here is the defect the rework removed",
              note="CUDA_VISIBLE_DEVICES carries the shared card's UUID")
    r.require(ADMIN_UUID not in visible, f"cuda_visible_devices names the administrative card: {visible!r}")

    used = alloc.get("devices_used") or alloc.get("run_devices") or []
    if used:
        uuids = {d.get("uuid") if isinstance(d, dict) else d for d in used}
        r.require(uuids <= {MAXQ_UUID}, f"the run records work on {sorted(uuids - {MAXQ_UUID})}",
                  note=f"{len(uuids)} device(s) recorded as used, all the shared card")

    # The telemetry sampler is the instrument that went wrong before, so its own output is read rather than a
    # summary of it: any per-phase row attributed to the administrative card is a failure however it got there.
    phases = load_csv(reports / "phase_summary.csv")
    if phases:
        stray = [row for row in phases if ADMIN_UUID in json.dumps(row)]
        r.require(not stray, f"{len(stray)} phase summary row(s) mention the administrative card",
                  note=f"{len(phases)} phase row(s), none attributed to the administrative card")
    return r


def item_3_memory_is_this_job(reports: Path, run: Path) -> Result:
    r = Result("3", "per-phase memory is this job's own footprint and is plausible against its allocation")
    phases = load_csv(reports / "phase_summary.csv")
    if not r.require(phases, f"missing or empty {reports / 'phase_summary.csv'}"):
        return r
    columns = set(phases[0])
    for required in ("job_peak_gpu_mem_gb", "device_peak_gpu_mem_gb"):
        r.require(required in columns, f"phase_summary.csv has no {required} column, so memory is not job-scoped")
    if not r.ok:
        return r

    budget_gb, budget_source = shard_budget_gb(run)
    inverted, overbudget, empty = [], [], []
    for row in phases:
        job, device = number(row.get("job_peak_gpu_mem_gb")), number(row.get("device_peak_gpu_mem_gb"))
        phase = row.get("phase") or row.get("name") or "?"
        if job is None:
            continue
        if job <= 0:
            empty.append(phase)
        if device is not None and job > device + 1e-6:
            inverted.append((phase, job, device))
        if job > budget_gb:
            overbudget.append((phase, job))

    r.require(not inverted,
              f"{len(inverted)} phase(s) report a job peak above the device peak, which is impossible: {inverted[:3]}")
    r.require(not overbudget,
              f"{len(overbudget)} phase(s) report a job peak above the {budget_gb:.1f} GB this job was allocated "
              f"({budget_source}): {overbudget[:3]}")
    measured = [number(row.get("job_peak_gpu_mem_gb")) for row in phases]
    measured = [v for v in measured if v is not None and v > 0]
    if measured:
        r.notes.append(f"{len(measured)} phase(s) with a measured job peak, largest {max(measured):.2f} GB against a "
                       f"{budget_gb:.1f} GB allocation ({budget_source})")
    r.require(len(measured) > 0, "no phase reports a nonzero job-scoped peak, so the column measures nothing")
    if len(empty) == len(phases):
        r.require(False, "every phase reports a zero job peak")

    # A co-tenant column that is always zero on a shared card is the old whole-device reading renamed.
    if "cotenant_peak_gpu_mem_gb" in columns:
        r.notes.append("co-tenant share is reported as its own column")
    else:
        r.require(False, "phase_summary.csv has no co-tenant column, so a neighbour's memory is silently inside some other number")

    if "gpu_active_s" in columns and "gpu_active_device_s" in columns:
        r.notes.append("GPU-active time separates this job from the device")
    return r


def item_4_physics_device(reports: Path, run: Path) -> Result:
    r = Result("4", "the physics device was chosen, authored and asserted rather than inherited")
    dynamics = load_json(reports / "physics_dynamics.json")
    if not r.require(dynamics, f"missing {reports / 'physics_dynamics.json'}"):
        return r
    device = dynamics.get("device")
    if not r.require(isinstance(device, dict),
                     f"physics_dynamics.json records device as {device!r} rather than a decision record, so the device was inherited"):
        return r
    r.require(device.get("asserted") is True, f"the physics device is not marked asserted: {device}")
    r.require(device.get("requested") or device.get("device"),
              f"the device record names no requested device: {device}",
              note=f"requested {device.get('requested') or device.get('device')}, runtime {device.get('runtime')}")
    requested, runtime = device.get("requested") or device.get("device"), device.get("runtime")
    if requested and runtime:
        r.require(str(requested) == str(runtime),
                  f"the physics device requested ({requested}) is not the one the runtime reported ({runtime})")
    r.require("PhysxSceneAPI" in json.dumps(device), "the device record does not say the scene API was authored")
    return r


def item_5_no_ungoverned_launches(reports: Path, run: Path) -> Result:
    r = Result("5", "every Kit launch went through the governed experience, with no exemption")
    kit = load_json(reports / "kit_start.json")
    if not r.require(kit, f"missing {reports / 'kit_start.json'}"):
        return r
    r.require(kit.get("state") == "kit_clean_start_pass", f"the clean-start state is {kit.get('state')!r}",
              note=f"clean start {kit.get('state')}, experience {Path(kit.get('experience', '?')).name}")

    # Every launch the run made is journalled, one JSON object per line; the summary above is not the record.
    journal = Path(kit.get("journal") or (run / "outputs" / "logs" / "kit_launches.jsonl"))
    if not r.require(journal.exists(), f"the launch journal {journal} is missing, so no launch was checked"):
        return r
    rows = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
    if not r.require(rows, f"{journal} is empty, so nothing was checked"):
        return r

    missing = [row for row in rows if "governed" not in row]
    r.require(not missing, f"{len(missing)} launch(es) carry no governed flag, so the path they took was not recorded")
    ungoverned = [row for row in rows if row.get("governed") is False]
    r.require(not ungoverned,
              f"{len(ungoverned)} Kit launch(es) started outside the governed experience: {[row.get('label') for row in ungoverned[:5]]}",
              note=f"{len(rows)} Kit launch(es), all governed")

    # The error policy is the other half: a governed launch that logged fatal records is not a clean one.
    dirty = [(row.get("label"), row.get("fatal_records"), row.get("tracebacks"))
             for row in rows if row.get("fatal_records") or row.get("tracebacks")]
    r.require(not dirty, f"{len(dirty)} launch(es) logged fatal records or tracebacks: {dirty[:4]}",
              note="no launch logged a fatal record or a traceback")
    bad_exit = [(row.get("label"), row.get("exit_code")) for row in rows
                if row.get("exit_code") not in (0, None) or row.get("timed_out")]
    r.require(not bad_exit, f"{len(bad_exit)} launch(es) exited nonzero or timed out: {bad_exit[:4]}")
    return r


def item_6_figure_counts(reports: Path, run: Path) -> Result:
    r = Result("6", "published figure counts were regenerated at close-out and agree with the documents")
    closeout = load_json(reports / "figure_publication_closeout.json")
    if not r.require(closeout, f"missing {reports / 'figure_publication_closeout.json'}; counts were not regenerated at run end"):
        return r
    ledger = load_csv(reports / "figure_ledger.csv")
    figures = closeout.get("figures")
    count = figures if isinstance(figures, int) else (len(figures) if figures is not None else None)
    if ledger is not None and count is not None:
        r.require(count == len(ledger),
                  f"close-out counts {count} figure(s) and figure_ledger.csv holds {len(ledger)}",
                  note=f"{count} figure(s), matching the ledger")

    lint = load_json(reports / "document_lint.json")
    if lint is not None:
        problems = lint.get("problems") if isinstance(lint, dict) else lint
        problems = problems or []
        r.require(not problems, f"the document lint reports {len(problems)} problem(s): {problems[:4]}",
                  note="the document lint found no contradiction between the documents and the artifacts")
    else:
        r.require(False, f"missing {reports / 'document_lint.json'}, so no numeric check ran over the documents")

    # The lint has to be the last thing that runs, or it validates documents that are later rewritten.
    order = load_json(reports / "document_lint.json") or {}
    when = order.get("ran_at_closeout")
    if when is not None:
        r.require(bool(when), "the document lint did not run at close-out")
    return r


def item_7_thin_pdfs(reports: Path, run: Path) -> Result:
    r = Result("7", "both thin-margin PDFs shipped beside the bundle")
    bundles = P1_ROOT / "bundles"
    run_id = run.name
    pdfs = sorted(bundles.glob(f"*{run_id}*.pdf"))
    if not r.require(pdfs, f"no PDF for {run_id} under {bundles}"):
        return r
    names = " ".join(p.name for p in pdfs)
    r.require(re.search(r"review", names), f"no review PDF among {[p.name for p in pdfs]}")
    r.require(re.search(r"notebook", names), f"no notebook PDF among {[p.name for p in pdfs]}; the whole-notebook stage did not run")
    for pdf in pdfs:
        size_mb = pdf.stat().st_size / 1e6
        r.notes.append(f"{pdf.name}: {size_mb:.1f} MB")
        r.require(pdf.read_bytes()[:5] == b"%PDF-", f"{pdf.name} is not a PDF")

    slim = sorted(bundles.glob(f"*{run_id}*_review_slim.tar.gz"))
    r.require(slim, f"no slim review bundle for {run_id}",
              note=f"slim review bundle {slim[0].name} ({slim[0].stat().st_size / 1e6:.1f} MB)" if slim else "")
    return r


CHECKS = (item_1_release_gate, item_2_one_card, item_3_memory_is_this_job, item_4_physics_device,
          item_5_no_ungoverned_launches, item_6_figure_counts, item_7_thin_pdfs)


def newest_run() -> Path:
    runs = sorted((P1_ROOT / "runs").glob("*_full_scientific"), key=lambda p: p.name)
    assert runs, f"no full_scientific run under {P1_ROOT / 'runs'}"
    return runs[-1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="run directory name; defaults to the newest full_scientific run")
    parser.add_argument("--json", action="store_true", help="print the verdict as JSON")
    args = parser.parse_args(argv)

    run = (P1_ROOT / "runs" / args.run_id) if args.run_id else newest_run()
    assert run.is_dir(), f"{run} is not a run directory"
    reports = run / "outputs" / "reports"

    results = [check(reports, run) for check in CHECKS]
    passed = sum(1 for result in results if result.ok)

    if args.json:
        print(json.dumps({"run_id": run.name, "passed": passed, "of": len(results), "open": passed == len(results),
                          "items": [{"item": r.item, "title": r.title, "ok": r.ok, "notes": r.notes,
                                     "failures": r.failures} for r in results]}, indent=2))
    else:
        print(f"exit gate for {run.name}\n")
        for result in results:
            print(f"  [{'pass' if result.ok else 'FAIL'}] {result.item}. {result.title}")
            for note in result.notes:
                print(f"          {note}")
            for failure in result.failures:
                print(f"          -> {failure}")
        print(f"\n{passed} of {len(results)} items pass; the gate is {'open' if passed == len(results) else 'closed'}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
