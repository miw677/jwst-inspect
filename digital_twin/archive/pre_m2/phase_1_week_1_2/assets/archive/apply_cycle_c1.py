"""Cycle C part 1: registry coverage at creation (findings 13), asset-validator retry plus inherited-defect reclassification, reproduction-drill binding to the current run (finding 11), and the extended kill-and-resume tamper cases."""
import ast
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def cell(i):
    return "".join(nb["cells"][i]["source"])


def put(i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)


def sub(i, old, new, count=1):
    s = cell(i)
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:80]!r}"
    put(i, s.replace(old, new))


# ---- knobs (cell 4) ----
s4 = cell(4)
if "VALIDATOR_RETRIES" not in s4:
    anchor = [l for l in s4.splitlines() if "VALIDATOR_TIMEOUT_S" in l and "knob(" in l][0]
    s4 = s4.replace(anchor, anchor + '\nVALIDATOR_RETRIES = knob("VALIDATOR_RETRIES", 2, int, units="attempts", source_note="a Kit container can crash after a completed stage and still exit 0 (observed run 20260802T215047Z_test: one stage validated, summary never written), so an absent summary is the crash signature and the whole step retries")')
anchor2 = [l for l in s4.splitlines() if "RESUME_DRILL_POLL_S" in l and "knob(" in l][0]
s4 = s4.replace(anchor2, anchor2 + '\nRESUME_DRILL_KILL_MAX_CKPTS = knob("RESUME_DRILL_KILL_MAX_CKPTS", 2, int, units="checkpoints", source_note="the kill lands at a seeded-random checkpoint count between one and this ceiling, so the drill never tests only the first-frame position")')
s4 = s4.replace('REGISTRY_VOLATILE_GLOBS = knob("REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log"',
                'REGISTRY_VOLATILE_GLOBS = knob("REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log"')
put(4, s4)

# ---- converted textures register at creation (cell 15) ----
sub(15, "    conversion_rows.append(row)",
        '    conversion_rows.append(row)\n    record_artifact(dst_path, producer="7.1 textures", sources=[src_path], note=f"converted texture, target colour space {row.get(\'target_usd_colorspace\', \'\')}")')

# ---- probe linear npy registers (cell 42) ----
sub(42, 'linear_report = write_linear_exr(probe_linear_npy, out_png.with_name(out_png.stem + "_linear.exr"), [CHECK_STAGES[stage_name]], RENDER_SPP, "PathTracing") if probe_linear_npy.exists() else {}',
        'linear_report = write_linear_exr(probe_linear_npy, out_png.with_name(out_png.stem + "_linear.exr"), [CHECK_STAGES[stage_name]], RENDER_SPP, "PathTracing") if probe_linear_npy.exists() else {}\n    if probe_linear_npy.exists():\n        record_artifact(probe_linear_npy, producer="9.1 render baseline", sources=[CHECK_STAGES[stage_name]], note="raw scene-linear annotator buffer behind the EXR companion")')

# ---- capture per-job registry import (cell 51) ----
sub(51, 'step_done("capture_suite", jobs=len(capture_timings), lanes=len(lanes), wall_s=round(capture_wall_s, 1))',
        '''# Per-job registry import (review finding 13): every file a capture lane wrote joins the central registry with its job as producer, so coverage is measured over the whole run tree rather than notebook-side writes alone.
registered_paths = {row["path"] for row in ARTIFACT_REGISTRY}
capture_imported = 0
for job in capture_job_list:
    job_dir = DIR_CAPTURE / job["name"]
    for artifact in sorted(pth for pth in job_dir.rglob("*") if pth.is_file()):
        if str(artifact.relative_to(RUN_ROOT)) not in registered_paths:
            record_artifact(artifact, producer=f"9.2 capture {job['name']}", sources=[Path(job["stage"])], note="imported from the capture lane job directory")
            capture_imported += 1
print(f"capture registry import: {capture_imported} artifact(s) registered from {len(capture_job_list)} job directories")
step_done("capture_suite", jobs=len(capture_timings), lanes=len(lanes), wall_s=round(capture_wall_s, 1))''')

# ---- capture jobs carry the generating code's hash so a code change invalidates checkpoints ----
sub(51, 'capture_job_list = scientific_jobs + (class_view_jobs if CLASS_VIEWS_ENABLE else []) + (presentation_jobs if EXTENDED_VISUALS else [])',
        '''capture_job_list = scientific_jobs + (class_view_jobs if CLASS_VIEWS_ENABLE else []) + (presentation_jobs if EXTENDED_VISUALS else [])
# The job hash covers the code that renders it: a capture-script change invalidates every checkpoint instead of silently resuming stale frames.
for _job in capture_job_list:
    _job["code_sha256"] = hashlib.sha256(CAPTURE_SCRIPT.encode()).hexdigest()''')

# ---- asset validator: retry loop plus inherited-defect reclassification (cell 39) ----
s39 = cell(39)
lines = s39.splitlines()
i_t = next(n for n, l in enumerate(lines) if l.strip() == "t_validator = time.time()")
i_run = next(n for n, l in enumerate(lines) if "run_streamed(validator_cmd" in l)
i_timeout = next(n for n, l in enumerate(lines) if "assert not validator_timed_out" in l)
i_read = next(n for n, l in enumerate(lines) if "validator_summary = json.loads(" in l)
run_line = lines[i_run].strip()
timeout_line = lines[i_timeout].strip()
retry_block = [
    "    t_validator = time.time()",
    '    summary_path = DIR_AUDIT / "asset_validator_summary.json"',
    "    for validator_attempt in range(1, VALIDATOR_RETRIES + 1):",
    "        summary_path.unlink(missing_ok=True)",
    "        " + run_line,
    "        " + timeout_line,
    "        if validator_code == 0 and summary_path.exists():",
    "            break",
    '        print(f"asset validator attempt {validator_attempt} incomplete (exit {validator_code}, summary written {summary_path.exists()}): Kit can crash after a completed stage and still exit 0, so a missing summary is the crash signature; last lines inline:")',
    "        for line in validator_lines[-CRASH_TAIL_LINES:]:",
    '            print(f"  validator| {line}")',
    '    assert validator_code == 0 and summary_path.exists(), f"asset validator incomplete after {VALIDATOR_RETRIES} attempt(s) (exit {validator_code}); see the inline tail above"',
    "    validator_summary = json.loads(summary_path.read_text())",
]
lines = lines[:i_t] + retry_block + lines[i_read + 1:]
put(39, "\n".join(lines) + "\n")

sub(39, '''        validator_rows.append({"stage": stage_entry["name"], "role": stage_entry["role"], "issues": stage_entry["issue_count"],
                               "failures": len(report["failures"]), "warnings": stage_entry["by_severity"].get("WARNING", 0),''',
        '''        # A failure citing a dependency the delivered-stage audit already proved unresolved is the delivered defect visible through composition, not an authored one; the flattened release candidate must still carry zero of either kind.
        delivered_defect_names = {Path(u).name for u in usd_unresolved_paths}
        inherited = [f for f in report["failures"] if any(name and name in f["message"] for name in delivered_defect_names)]
        validator_rows.append({"stage": stage_entry["name"], "role": stage_entry["role"], "issues": stage_entry["issue_count"],
                               "failures": len(report["failures"]), "inherited_delivered": len(inherited), "warnings": stage_entry["by_severity"].get("WARNING", 0),''')
sub(39, '''    release_failures = sum(r["failures"] for r in validator_rows if r["stage"] in release_validator_names)
    delivered_failures = sum(r["failures"] for r in validator_rows if r["stage"] not in release_validator_names)''',
        '''    release_failures = sum(r["failures"] - r["inherited_delivered"] for r in validator_rows if r["stage"] in release_validator_names)
    delivered_failures = sum(r["failures"] for r in validator_rows if r["stage"] not in release_validator_names) + sum(r["inherited_delivered"] for r in validator_rows if r["stage"] in release_validator_names)''')

# ---- reproduction drill binds to the current run (cell 61) ----
sub(61, '''    if not drill_problems and (drill_record["status"] != "reproduced" or drill_record["mismatched"]):
        drill_problems.append(f"drill status {drill_record['status']} with {len(drill_record['mismatched'])} mismatches")''',
        '''    if not drill_problems and (drill_record["status"] != "reproduced" or drill_record["mismatched"]):
        drill_problems.append(f"drill status {drill_record['status']} with {len(drill_record['mismatched'])} mismatches")
    if not drill_problems and drill_record["source_run_id"] != RUN_ID:
        drill_problems.append(f"drill reproduced run {drill_record['source_run_id']}, not this run; rerun it against this run's verified bundle after packaging")
    if not drill_problems and not drill_record.get("bundle_sha256"):
        drill_problems.append("drill record carries no bundle hash; a drill that does not name the exact bundle it reproduced is not evidence for this package")''')

# ---- kill-and-resume: randomized position plus the tamper cases (cell 51) ----
sub(51, '''def drill_killer():
    """Watch for the first frame checkpoint of the drill job, then SIGTERM the drill lane's whole process group."""
    deadline = time.time() + CAPTURE_TIMEOUT_S
    while time.time() < deadline:
        states = sorted(drill_dir.glob("frame_*.state.json"))
        if states and "proc" in drill_holder:
            drill_kill_result["checkpoint_seen"] = states[0].name
            os.killpg(drill_holder["proc"].pid, signal.SIGTERM)
            drill_kill_result["killed_utc"] = utc_now()
            return
        time.sleep(RESUME_DRILL_POLL_S)''',
        '''drill_kill_after = int(np.random.RandomState(GLOBAL_SEED).randint(1, max(min(RESUME_DRILL_KILL_MAX_CKPTS, RESUME_DRILL_FRAMES - 1), 1) + 1))

def drill_killer():
    """Watch the drill job's checkpoints and SIGTERM the lane's whole process group once the seeded-random kill position is reached, so the drill does not always test the first-frame position."""
    deadline = time.time() + CAPTURE_TIMEOUT_S
    while time.time() < deadline:
        states = sorted(drill_dir.glob("frame_*.state.json"))
        if len(states) >= drill_kill_after and "proc" in drill_holder:
            drill_kill_result["checkpoint_seen"] = states[-1].name
            drill_kill_result["kill_after_checkpoints"] = drill_kill_after
            os.killpg(drill_holder["proc"].pid, signal.SIGTERM)
            drill_kill_result["killed_utc"] = utc_now()
            return
        time.sleep(RESUME_DRILL_POLL_S)''')

sub(51, '''drill_sidecar = json.loads((drill_dir / "frames_sidecar.json").read_text())
assert drill_sidecar["resumed_frames"] >= 1, f"resume drill recomputed every frame (resumed {drill_sidecar['resumed_frames']}); checkpoint validation failed"
drill_record = {''',
        '''drill_sidecar = json.loads((drill_dir / "frames_sidecar.json").read_text())
assert drill_sidecar["resumed_frames"] >= 1, f"resume drill recomputed every frame (resumed {drill_sidecar['resumed_frames']}); checkpoint validation failed"

# Tamper cases (review finding 11): each relaunch breaks one checkpoint property and must behave exactly as documented; damaged evidence recomputes, untouched evidence resumes, and a changed configuration or code hash invalidates everything.
def drill_relaunch(case, job_spec, expected_resumed):
    """Relaunch the drill job after one tamper and assert the resume count matches the documented expectation exactly."""
    code_r, lines_r = run_capture_lane(0, [job_spec], resume=True, timings_name=f"capture_timings_resume_drill_{case}.json")
    assert code_r == 0, f"drill tamper case {case} relaunch failed (exit {code_r}): " + " | ".join(lines_r[-4:])
    resumed = int(json.loads((drill_dir / "frames_sidecar.json").read_text())["resumed_frames"])
    assert resumed == expected_resumed, f"drill tamper case {case}: resumed {resumed} frames, expected exactly {expected_resumed}"
    return {"case": case, "relaunch_exit": code_r, "resumed_frames": resumed, "expected_resumed": expected_resumed}

drill_states = sorted(drill_dir.glob("frame_*.state.json"))
corrupt_output = drill_dir / sorted(json.loads(drill_states[0].read_text())["outputs"])[0]
corrupt_bytes = corrupt_output.read_bytes()
corrupt_output.write_bytes(b"tampered" + corrupt_bytes[8:])
tamper_rows = [drill_relaunch("corrupt_checkpoint", drill_job, RESUME_DRILL_FRAMES - 1)]
missing_output = drill_dir / sorted(json.loads(drill_states[min(1, len(drill_states) - 1)].read_text())["outputs"])[0]
missing_output.unlink()
tamper_rows.append(drill_relaunch("missing_output", drill_job, RESUME_DRILL_FRAMES - 1))
tamper_rows.append(drill_relaunch("config_hash_change", dict(drill_job, spp=RESUME_DRILL_SPP * 2), 0))
tamper_rows.append(drill_relaunch("code_hash_change", dict(drill_job, code_sha256="drill_code_change_probe"), 0))
print("drill tamper cases: " + "; ".join(f"{r['case']} resumed {r['resumed_frames']}/{RESUME_DRILL_FRAMES}" for r in tamper_rows))
drill_record = {''')

sub(51, '''    "first_pass_exit": kill_code, "resume_exit": resume_code, "resumed_frames": int(drill_sidecar["resumed_frames"]),
    "resume_wall_s": round(time.time() - t_resume, 1),
    "note": "first pass killed by process-group SIGTERM after its first frame checkpoint; relaunch validated the checkpoint hashes and skipped the finished frames",
}''',
        '''    "first_pass_exit": kill_code, "resume_exit": resume_code, "resumed_frames": int(drill_sidecar["resumed_frames"]),
    "resume_wall_s": round(time.time() - t_resume, 1), "kill_after_checkpoints": drill_kill_result.get("kill_after_checkpoints"),
    "tamper_cases": tamper_rows,
    "note": "first pass killed by process-group SIGTERM at a seeded-random checkpoint position; the relaunch validated checkpoint hashes and skipped finished frames, corrupt and missing evidence recomputed exactly one frame each, and a configuration or code hash change invalidated every checkpoint; downstream consumers re-read capture artifacts every run, so no stale downstream reuse path exists",
}''')

for i in (4, 15, 39, 42, 51, 61):
    ast.parse(cell(i))
p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("cycle C part 1 applied; all edited cells parse")
