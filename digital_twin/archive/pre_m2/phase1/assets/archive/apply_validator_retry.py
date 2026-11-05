"""Retry the asset-validator step when Kit crashes after a completed stage and still exits 0 (observed run 20260802T215047Z_test); span-based edit so no transcription of existing lines is needed."""
import ast
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())

s4 = "".join(nb["cells"][4]["source"])
if "VALIDATOR_RETRIES" not in s4:
    anchor = [l for l in s4.splitlines() if "VALIDATOR_TIMEOUT_S" in l and "knob(" in l][0]
    s4 = s4.replace(anchor, anchor + '\nVALIDATOR_RETRIES = knob("VALIDATOR_RETRIES", 2, int, units="attempts", source_note="a Kit container can crash after a completed stage and still exit 0 (observed run 20260802T215047Z_test: one stage validated, summary never written), so an absent summary is the crash signature and the whole step retries")')
    nb["cells"][4]["source"] = s4.splitlines(keepends=True)

s39 = "".join(nb["cells"][39]["source"])
lines = s39.splitlines()
i_t = next(n for n, l in enumerate(lines) if l.strip() == "t_validator = time.time()")
i_run = next(n for n, l in enumerate(lines) if "run_streamed(validator_cmd" in l)
i_timeout = next(n for n, l in enumerate(lines) if "assert not validator_timed_out" in l)
i_assert = next(n for n, l in enumerate(lines) if "assert validator_code == 0," in l)
i_read = next(n for n, l in enumerate(lines) if 'validator_summary = json.loads((DIR_AUDIT / "asset_validator_summary.json").read_text())' in l.strip() or "validator_summary = json.loads(" in l)
run_line = lines[i_run].strip()
timeout_line = lines[i_timeout].strip()

new_block = [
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
lines = lines[:i_t] + new_block + lines[i_read + 1:]
nb["cells"][39]["source"] = ("\n".join(lines) + "\n").splitlines(keepends=True)
ast.parse("\n".join(lines))
p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("validator retry applied and cell 39 parses")
