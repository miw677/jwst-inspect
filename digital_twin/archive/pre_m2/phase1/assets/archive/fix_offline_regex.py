"""Fix the offline-HTML scrub patterns in the generated package_run.py: no quote characters inside the regexes, so the generated file parses regardless of quoting layers. Also add the closing registry sweep that the aborted edit did not save."""
import ast
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())

s27 = "".join(nb["cells"][27]["source"])
i0 = s27.find("PACKAGE_SCRIPT = '''") + len("PACKAGE_SCRIPT = '''")
i1 = s27.find("'''", i0)
ps = s27[i0:i1]
lines = ps.splitlines()
fixed = 0
for n, l in enumerate(lines):
    if "cdn_tags = re.findall(" in l:
        lines[n] = '    cdn_tags = re.findall(r"<script[^>]*https?://[^>]*>\\\\s*</script>|<link[^>]*https?://[^>]*>", html_text)'
        fixed += 1
    if "leftovers = re.findall(" in l:
        lines[n] = '    leftovers = re.findall(r"https?://cdn[^\\\\s)>]+", html_text)'
        fixed += 1
assert fixed == 2, f"fixed {fixed} lines, expected 2"
ps = "\n".join(lines)
compile(ps, "<package_run>", "exec")
s27 = s27[:i0] + ps + s27[i1:]
nb["cells"][27]["source"] = s27.splitlines(keepends=True)

s63 = "".join(nb["cells"][63]["source"])
if "closing registry sweep" not in s63.lower():
    anchor = "registry_by_path = {}"
    assert s63.count(anchor) == 1
    sweep = '''# Closing sweep: control evidence authored by raw writes (negative-control render sets, control manifests, dependency controls) joins the registry with its owning workstream as producer, so coverage counts provenance rather than write style.
sweep_producers = {"outputs/audit": "8 validation controls", "usd_files": "8 authored stages", "outputs/capture": "9.2 capture", "outputs/renders": "9.1 render baseline", "outputs/logs": "13 telemetry"}
registered_now = {row["path"] for row in ARTIFACT_REGISTRY}
swept = 0
for artifact in sorted(pth for pth in RUN_ROOT.rglob("*") if pth.is_file()):
    rel = str(artifact.relative_to(RUN_ROOT))
    if rel in registered_now or any(fnmatch.fnmatch(rel, pattern) for pattern in [g.strip() for g in REGISTRY_VOLATILE_GLOBS.split(",")]):
        continue
    producer = next((label for prefix, label in sweep_producers.items() if rel.startswith(prefix)), None)
    if producer:
        record_artifact(artifact, producer=producer, note="registered by the closing sweep; authored by the cell owning this directory")
        swept += 1
print(f"closing registry sweep registered {swept} control and evidence file(s)")
''' + anchor
    nb["cells"][63]["source"] = s63.replace(anchor, sweep).splitlines(keepends=True)

for i in (27, 63):
    ast.parse("".join(nb["cells"][i]["source"]))
p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("offline regexes fixed and closing sweep added; package_run compiles")
