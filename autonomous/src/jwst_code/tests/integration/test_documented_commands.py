"""Every command-line option that HOW_TO_USE.md documents for the report tools exists in its parser."""

from launchers import record_training_env
from launchers import run_report
from pathlib import Path
import argparse
import pytest
import re

ROOT = Path(__file__).resolve().parents[2]


def _section(title):
    text = (ROOT / "HOW_TO_USE.md").read_text(encoding="utf-8")
    start = text.index(title)
    following = text.find("\n## ", start + 1)
    following_sub = text.find("\n### ", start + 1)
    ends = [i for i in (following, following_sub) if i != -1]
    return text[start:min(ends) if ends else len(text)]


def _options(main):
    captured = {}
    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        captured["parser"] = self
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        with pytest.raises(SystemExit):
            main([])
    finally:
        argparse.ArgumentParser.parse_args = original
    return set(captured["parser"]._option_string_actions)


@pytest.mark.parametrize("module, command", [(run_report, "launchers.run_report"),
                                             (record_training_env, "launchers.record_training_env")])
def test_documented_flags_exist(module, command):
    section = _section("### 2.9 Safety reports and the R2P gap")
    commands = [c for c in _documented_commands(section) if command in c]
    assert commands
    documented = {flag for c in commands for flag in re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", c)}
    assert documented and documented <= _options(module.main)


def _documented_commands(section):
    """Whole shell commands from the section's code blocks, with backslash continuations joined."""
    blocks = section.split("```")[1::2]
    commands = []
    for block in blocks:
        current = ""
        for line in block.splitlines():
            if line.lstrip().startswith("#"):
                continue
            current += " " + line.rstrip().rstrip("\\")
            if not line.rstrip().endswith("\\"):
                commands.append(current.strip())
                current = ""
    return [c for c in commands if c]


def test_documented_environment_knobs_are_read_by_the_report():
    source = (ROOT / "autonomous/evaluation/run_report.py").read_text(encoding="utf-8")
    knobs = set(re.findall(r"`((?:REPORT|R2P|STANDOFF|POLICY)_[A-Z_]+)`", _section("### 2.9")))
    assert knobs and all(f'"{knob}"' in source for knob in knobs)
