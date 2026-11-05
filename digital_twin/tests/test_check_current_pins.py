"""The currency guard: live code names only current Digital Twin versions, and every exemption is history, lineage or a pending repin with its card."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_current_pins", ROOT / "tools" / "check_current_pins.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

KNOBS = tool.knobs()
CURRENT = {"jwst_inspect_scene": "v4", "inspector_microsat": "v3"}
ALIASES = {"inspector_microsat_v2": ("inspector_microsat", "v2")}
RULES = {
    "scope": ["config", "tools"],
    "history": [{"glob": "config/brief/*", "reason": "published brief input"}],
    "lineage": [{"path": "config/design.json", "reference": "inspector_microsat/versions/v2", "reason": "derived design"}],
    "pending": [{"glob": "config/render/*", "card": "G1-27", "reason": "repinned by the settings request"}],
}
REGISTRY = {"probe_v1": ("executed", "inspector_physics"), "survey_v2": ("registered", "inspector_physics"), "sweep_v1": ("executed", "inspector_physics"), "sweep_v2": ("executed", "inspector_physics")}


def package(tmp_path: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def states(tmp_path: Path, files: dict[str, str]) -> dict[str, str]:
    refs = tool.scan(package(tmp_path, files), tmp_path / "assets", CURRENT, ALIASES, REGISTRY, RULES)
    return {f"{r.path}|{r.reference}": r.state for r in refs}


def test_a_retired_version_in_a_live_default_is_refused_and_the_current_one_passes(tmp_path):
    found = states(tmp_path, {"tools/run.py": 'S = "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/x.usda"\nT = "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/x.usda"\n'})
    assert found == {"tools/run.py|jwst_inspect_scene/versions/v2": "retired"}


def test_a_legacy_alias_path_is_refused_but_a_file_or_text_sharing_its_name_is_not(tmp_path):
    found = states(tmp_path, {"tools/run.py": 'A = "/data/shared/assets/digital_twin/inspector_microsat_v2"\nB = root / "inspector_microsat_v2.usd"\n"""Build inspector_microsat_v2 from its skeleton."""\n'})
    assert found == {"tools/run.py|digital_twin/inspector_microsat_v2": "retired"}


def test_history_lineage_and_pending_are_classified_with_their_reasons(tmp_path):
    v2 = "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"
    found = states(tmp_path, {"config/brief/strip.json": v2, "config/design.json": v2, "config/render/settings.yaml": v2})
    assert found == {
        "config/brief/strip.json|inspector_microsat/versions/v2": "history",
        "config/design.json|inspector_microsat/versions/v2": "lineage",
        "config/render/settings.yaml|inspector_microsat/versions/v2": "pending",
    }


def test_an_executed_experiment_owns_its_tool_but_a_registered_one_stays_live(tmp_path):
    v2 = "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"
    found = states(tmp_path, {"tools/probe.py": v2, "config/survey_v2.yaml": v2})
    assert found == {"tools/probe.py|inspector_microsat/versions/v2": "history", "config/survey_v2.yaml|inspector_microsat/versions/v2": "retired"}


def test_a_tool_two_experiment_versions_could_own_stays_live(tmp_path):
    found = states(tmp_path, {"tools/sweep.py": "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"})
    assert found == {"tools/sweep.py|inspector_microsat/versions/v2": "retired"}


def test_a_release_spec_of_a_published_version_is_history_and_an_unpublished_one_is_live(tmp_path):
    (tmp_path / "assets/digital_twin/inspector_microsat/versions/v2").mkdir(parents=True)
    rules = {**RULES, "scope": ["config"]}
    v2 = "/data/shared/assets/digital_twin/inspector_microsat/versions/v2"
    pkg = package(tmp_path, {"config/releases/inspector_microsat_v2.yaml": v2, "config/releases/inspector_microsat_v9.yaml": v2})
    found = {r.path: r.state for r in tool.scan(pkg, tmp_path / "assets", {**CURRENT, "inspector_microsat": "v3"}, {}, REGISTRY, rules)}
    assert found == {"config/releases/inspector_microsat_v2.yaml": "history", "config/releases/inspector_microsat_v9.yaml": "retired"}


def test_a_pending_repin_without_its_card_is_refused(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("schema: dt-currency-rules-v1\nscope: [config]\npending:\n  - glob: config/x.yaml\n    reason: later\n", encoding="utf-8")
    try:
        tool.load_rules(path)
    except SystemExit as refusal:
        assert "names no card" in str(refusal)
    else:
        raise AssertionError("a pending repin without a card was accepted")


@readable.needs(KNOBS["current"], KNOBS["legacy"])
def test_the_package_names_no_retired_version_in_live_code():
    current = tool.current_versions(KNOBS["current"])
    aliases = tool.legacy_aliases(KNOBS["legacy"])
    rules = tool.load_rules(ROOT / "config/currency/currency_rules.yaml")
    refs = tool.scan(ROOT, KNOBS["assets"], current, aliases, tool.experiment_status(ROOT), rules)
    retired = [f"{r.path}:{r.line} {r.reference}" for r in refs if r.state == "retired"]
    assert retired == []
