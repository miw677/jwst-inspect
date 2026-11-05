"""A scientific run is named by its frozen configuration, so a rerun continues the run that shares it or is a new one.

Every execution used to start a new run directory named after the clock, and resuming an existing one meant
pasting its id into DT_P1_RESUME_RUN_ID by hand. That is the wrong default for how this notebook is actually
worked on. Almost every rerun is the same scientific run being carried further after a defect was fixed: the
sample-count ladder rendering black, the sunshield membranes coincident, the drill's container refused by the
runtime. None of those changed a knob. Each of them cost a full recomputation of the thirty-odd steps that had
already committed, because a fresh clock reading is a fresh directory and a fresh directory has no checkpoints.

So the identity of a scientific run becomes what it always should have been: the frozen configuration, minus the
identity and execution-context knobs that legitimately differ between a run and its own continuation. That is
STABLE_CONFIG_HASH, which already exists and already governs which checkpoints validate. This makes it govern
which directory the run enters as well, which is the same question asked one step earlier.

Where the decision goes matters. It sits at the configuration freeze, which is the first moment the frozen
configuration exists and the last moment before the run directory is created: the registry ends and the hash is
computed in section 4, and section 4.4 creates the tree. Deciding earlier would mean guessing at knob values that
have not been read yet; deciding later would mean having already written into the wrong tree.

Continuation is verified rather than assumed. A candidate qualifies when the stable configuration text it recorded
is byte-identical to this attempt's, so a run whose science differs is never continued into: it is a different
scientific run and gets its own directory. A knob change therefore starts a new run, while a code fix continues
the old one, which is exactly the distinction the person running this needs and the one the clock cannot make.

Two attempts must not share a tree. A continuation refuses a candidate that is still being written to, because the
failure mode otherwise is an interactive kernel and a batch job committing checkpoints over each other's
deliverables, which produces a tree no one can attribute. Liveness is a heartbeat file rather than a lock: a
process killed by the scheduler cannot release a lock, and a run nobody can continue because a dead process holds
its lock is the same outage in a different costume.

The decision is printed with its reasons, and it names every candidate it rejected and why. A run that silently
adopted thirty committed steps would be indistinguishable from one that measured them.
"""
from __future__ import annotations

from nbedit import Notebook

REGISTRY_CELL = 'RESUME_RUN_ID = knob("RESUME_RUN_ID"'
FREEZE_CELL = "STABLE_CONFIG_HASH = hashlib.sha256(STABLE_CONFIG_YAML_TEXT.encode()).hexdigest()"
# Named by a line this workstream does not itself rewrite: the first edit below replaces the runs-root assignment,
# and a marker that an earlier edit removes cannot locate the cell for the edits after it.
ISOLATION_CELL = "DONOR_ROOT = RUNS_ROOT / DONOR_RUN_ID if DONOR_RUN_ID else None"


def _the_choice_is_a_knob(nb: Notebook) -> None:
    nb.sub(
        'RESUME_RUN_ID = knob("RESUME_RUN_ID", "", source_note="set to a prior run id to resume its checkpoints instead of starting fresh")\n',
        'RESUME_RUN_ID = knob("RESUME_RUN_ID", "", source_note="set to a prior run id to resume its checkpoints instead of starting fresh. Naming one here is the explicit form of the choice RUN_CONTINUE makes by configuration")\n'
        'RUN_CONTINUE = knob("RUN_CONTINUE", "auto", valid="auto|new|<run id>", '
        'source_note="whether this execution continues a scientific run already on disk or starts a new one. '
        "auto continues the newest run whose frozen configuration is byte-identical to this one, which is what a "
        "rerun after a fixed defect is; new always starts a fresh directory, which is what a knob change deserves "
        "and what an independent repeat of a published measurement requires; a run id continues that run and "
        "refuses if its configuration differs. The decision is made at the configuration freeze, because that is "
        "the first moment this run knows what it is configured to do and the last moment before it has a directory "
        'to write into")\n'
        'RUN_CONTINUE_STALE_AFTER_S = knob("RUN_CONTINUE_STALE_AFTER_S", 900.0, float, units="s", '
        'source_note="how long a run\'s heartbeat may go unwritten before another execution may continue its tree. '
        "A run holding the tree writes its heartbeat every RUN_HEARTBEAT_S; fifteen minutes is well above that and "
        "above the longest gap a healthy run leaves, which is one contained render child. It is a heartbeat rather "
        "than a lock because a process the scheduler kills cannot release a lock, and a tree no one can continue "
        'because a dead process holds it is the same outage as a corrupted one")\n'
        'RUN_HEARTBEAT_S = knob("RUN_HEARTBEAT_S", 60.0, float, units="s", '
        'source_note="how often the run rewrites the heartbeat that tells another execution its tree is in use")\n'
        'RUN_CONTINUE_REPORT_ROWS = knob("RUN_CONTINUE_REPORT_ROWS", 6, int, units="run directories", '
        'source_note="how many candidate runs the continuation decision lists with its verdict on each. The decision '
        "is only auditable if it says what it rejected, and this project accumulates run directories faster than a "
        'reader wants to scroll through them")\n',
        cell=REGISTRY_CELL,
    )


def _the_freeze_decides_which_run_this_is(nb: Notebook) -> None:
    nb.sub(
        FREEZE_CELL + "\ndel _stable_cfg\n",
        FREEZE_CELL + "\ndel _stable_cfg\n"
        "\n"
        "# 4.3.1 Which scientific run is this? The frozen configuration above names it, so the question of which\n"
        "# directory to write into is the same question as which configuration this is, asked one step earlier. Every\n"
        "# candidate is judged on the stable configuration text it recorded: byte-identical means the same scientific\n"
        "# run carried further, and anything else means a different one that gets its own tree.\n"
        "RUN_HEARTBEAT_NAME = \"RUNNING.json\"\n"
        "\n"
        "def run_heartbeat_age_s(run_dir, now=None):\n"
        '    """Seconds since a run last wrote its heartbeat, or None when it never did."""\n'
        "    beat = run_dir / RUN_HEARTBEAT_NAME\n"
        "    if not beat.is_file():\n"
        "        return None\n"
        "    try:\n"
        "        held = json.loads(beat.read_text())\n"
        "    except (json.JSONDecodeError, OSError):\n"
        "        return None\n"
        "    return max(0.0, (now if now is not None else time.time()) - float(held.get('heartbeat_epoch', 0.0)))\n"
        "\n"
        "def continuation_candidates(runs_root, stable_text, stale_after_s, now=None):\n"
        '    """Every run on disk that this configuration could continue, newest first, each with a verdict."""\n'
        "    judged = []\n"
        "    for run_dir in sorted((p for p in runs_root.glob('*') if p.is_dir()), reverse=True):\n"
        "        recorded = run_dir / 'checkpoints' / 'step_ckpt_config.yaml'\n"
        "        committed = sorted(p.stem.replace('step_', '') for p in (run_dir / 'checkpoints').glob('step_*.json'))\n"
        "        age_s = run_heartbeat_age_s(run_dir, now=now)\n"
        "        if not recorded.is_file():\n"
        "            verdict = 'no frozen configuration recorded, so nothing says what it was measuring'\n"
        "        elif recorded.read_text() != stable_text:\n"
        "            verdict = 'a different frozen configuration, so it is a different scientific run'\n"
        "        elif (run_dir / 'DRY_RUN.json').exists():\n"
        "            verdict = 'a dry execution, whose container children were replayed rather than run'\n"
        "        elif not committed:\n"
        "            verdict = 'this configuration, but no step has committed yet, so there is nothing to carry forward'\n"
        "        elif age_s is not None and age_s < stale_after_s:\n"
        "            verdict = f'in use: heartbeat {age_s:.0f}s old, under the {stale_after_s:.0f}s staleness bar'\n"
        "        else:\n"
        "            verdict = 'continuable'\n"
        "        judged.append({'run_id': run_dir.name, 'verdict': verdict, 'committed_steps': len(committed),\n"
        "                       'heartbeat_age_s': None if age_s is None else round(age_s, 1)})\n"
        "    return judged\n"
        "\n"
        "def choose_run(choice, runs_root, stable_text, fresh_run_id, stale_after_s, now=None):\n"
        '    """Return (run_id, continuing, reason, candidates) for one RUN_CONTINUE choice."""\n'
        "    candidates = continuation_candidates(runs_root, stable_text, stale_after_s, now=now)\n"
        "    open_ones = [c for c in candidates if c['verdict'] == 'continuable']\n"
        "    if choice == 'new':\n"
        "        return fresh_run_id, False, ('a new run was asked for, so this measures itself from the start'\n"
        "                                    + (f'; {len(open_ones)} run(s) with this configuration were left alone' if open_ones else '')), candidates\n"
        "    if choice != 'auto':\n"
        "        named = next((c for c in candidates if c['run_id'] == choice), None)\n"
        "        assert named is not None, (\n"
        "            f'RUN_CONTINUE names {choice}, which is not a run directory under {runs_root}. The runs this "
        "configuration could continue are: ' + (', '.join(c['run_id'] for c in open_ones) or 'none'))\n"
        "        assert named['verdict'] == 'continuable', (\n"
        "            f\"RUN_CONTINUE names {choice}, which cannot be continued: {named['verdict']}. Continuing it would \"\n"
        "            'mix two configurations in one tree, or two writers in one directory, and the resulting evidence '\n"
        "            'could not be attributed to either')\n"
        "        return choice, True, f\"it was named explicitly and carries {named['committed_steps']} committed step(s) of this configuration\", candidates\n"
        "    if not open_ones:\n"
        "        blocked = [c for c in candidates if c['verdict'].startswith('in use')]\n"
        "        return fresh_run_id, False, ('no run on disk carries this configuration with committed work'\n"
        "                                    + (f\", though {len(blocked)} is in use: {blocked[0]['run_id']}\" if blocked else '')\n"
        "                                    + ', so this starts a new one'), candidates\n"
        "    picked = open_ones[0]\n"
        "    return picked['run_id'], True, (f\"its frozen configuration is byte-identical to this one and it carries \"\n"
        "                                   f\"{picked['committed_steps']} committed step(s), so this is that run carried further\"), candidates\n"
        "\n"
        "_fresh_run_id = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'_{RUN_MODE}'\n"
        "# An explicit resume id is the same instruction as naming that run to continue, so the two are one decision.\n"
        "_run_choice = RESUME_RUN_ID or RUN_CONTINUE\n"
        "print(f'4.3.1 Run continuation: deciding on {_run_choice!r} against the runs already under {RUNS_ROOT_PROBE}, on the frozen configuration {STABLE_CONFIG_HASH[:16]}')\n"
        "RUN_ID, RESUMING, RUN_CONTINUE_REASON, RUN_CONTINUE_CANDIDATES = choose_run(\n"
        "    _run_choice, RUNS_ROOT_PROBE, STABLE_CONFIG_YAML_TEXT, _fresh_run_id, RUN_CONTINUE_STALE_AFTER_S)\n"
        "RESUME_RUN_ID = RUN_ID if RESUMING else ''\n"
        "# The config table recorded the provisional identity this cell has just decided against, so the rows are\n"
        "# corrected and the identity-bearing hash recomputed. STABLE_CONFIG_HASH excludes both knobs by construction\n"
        "# and does not move, which is what lets it name the run in the first place.\n"
        "for _row in _CONFIG_ROWS:\n"
        "    if _row['knob'] == 'RUN_ID':\n"
        "        _row['value'] = RUN_ID\n"
        "    elif _row['knob'] == 'RESUME_RUN_ID':\n"
        "        _row['value'] = RESUME_RUN_ID\n"
        "CONFIG_YAML_TEXT = yaml.safe_dump({r['knob']: {'value': r['value'], 'source': r['source'], 'units': r['units'], 'valid': r['valid'], 'note': r['note']} for r in _CONFIG_ROWS}, sort_keys=True)\n"
        "CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()\n"
        "config_df = dframe('config', _CONFIG_ROWS)\n"
        "print(f\"4.3.1 Run continuation: {'continuing' if RESUMING else 'starting'} {RUN_ID}, because {RUN_CONTINUE_REASON}\")\n"
        "for _candidate in RUN_CONTINUE_CANDIDATES[:RUN_CONTINUE_REPORT_ROWS]:\n"
        "    print(f\"   {_candidate['run_id']}: {_candidate['verdict']}\" + (f\" ({_candidate['committed_steps']} committed step(s))\" if _candidate['committed_steps'] else ''))\n"
        "if len(RUN_CONTINUE_CANDIDATES) > RUN_CONTINUE_REPORT_ROWS:\n"
        "    print(f'   and {len(RUN_CONTINUE_CANDIDATES) - RUN_CONTINUE_REPORT_ROWS} older run directory(ies) not listed')\n",
        cell=FREEZE_CELL,
    )


def _the_config_table_is_built_after_the_decision(nb: Notebook) -> None:
    """The table and the identity hash move below the decision, since the decision rewrites two of their rows."""
    nb.sub(
        'config_df = dframe("config", _CONFIG_ROWS)\n'
        'CONFIG_YAML_TEXT = yaml.safe_dump({r["knob"]: {"value": r["value"], "source": r["source"], "units": r["units"], "valid": r["valid"], "note": r["note"]} for r in _CONFIG_ROWS}, sort_keys=True)\n'
        "CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()\n",
        "# The identity-bearing text and hash are built here from the frozen rows and rebuilt in 4.3.1 below, which is\n"
        "# where the run learns its own id: two of these rows carry that id, and a table that stated the provisional\n"
        "# one would disagree with the directory the run then writes into.\n"
        "CONFIG_YAML_TEXT = yaml.safe_dump({r[\"knob\"]: {\"value\": r[\"value\"], \"source\": r[\"source\"], \"units\": r[\"units\"], \"valid\": r[\"valid\"], \"note\": r[\"note\"]} for r in _CONFIG_ROWS}, sort_keys=True)\n"
        "CONFIG_HASH = hashlib.sha256(CONFIG_YAML_TEXT.encode()).hexdigest()\n"
        "# Where the candidate runs are looked for, named before the isolation cell builds the rest of the paths,\n"
        "# because the decision that needs it happens at the freeze and the tree is created after.\n"
        "RUNS_ROOT_PROBE = P1_ROOT / \"runs\"\n",
        cell=FREEZE_CELL,
    )


def _the_isolation_cell_takes_the_decision_as_made(nb: Notebook) -> None:
    nb.sub(
        'RUNS_ROOT = P1_ROOT / "runs"\n',
        "# The run's identity was decided at the configuration freeze in 4.3.1, which is the first moment the frozen\n"
        "# configuration that names a scientific run exists. RESUMING is that decision, not a separate one.\n"
        'RUNS_ROOT = RUNS_ROOT_PROBE\n',
        cell=ISOLATION_CELL,
    )
    nb.sub(
        "RESUMING = bool(RESUME_RUN_ID)\n",
        "",
        cell=ISOLATION_CELL,
    )


def _the_tree_says_it_is_in_use(nb: Notebook) -> None:
    nb.sub(
        "for _d in (RUNS_ROOT, RELEASES_ROOT / \"candidate\", RELEASES_ROOT / \"approved\"):\n"
        "    _d.mkdir(parents=True, exist_ok=True)\n",
        "for _d in (RUNS_ROOT, RELEASES_ROOT / \"candidate\", RELEASES_ROOT / \"approved\"):\n"
        "    _d.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "# This tree is in use, restated on a timer for as long as this process lives. Another execution reads it and\n"
        "# declines to continue this run rather than committing checkpoints over it. A heartbeat rather than a lock:\n"
        "# nothing a killed process leaves behind can be trusted to have been cleaned up, and a tree no one can\n"
        "# continue because a dead run still claims it is the same outage as a tree two runs wrote at once.\n"
        "RUN_ROOT.mkdir(parents=True, exist_ok=True)\n"
        "RUN_HEARTBEAT_PATH = RUN_ROOT / RUN_HEARTBEAT_NAME\n"
        "\n"
        "def write_heartbeat():\n"
        '    """Restate that this process holds this run tree."""\n'
        "    RUN_HEARTBEAT_PATH.write_text(json.dumps(\n"
        "        {\"run_id\": RUN_ID, \"pid\": os.getpid(), \"host\": socket.gethostname(), \"user\": getpass.getuser(),\n"
        "         \"slurm_job\": os.environ.get(\"SLURM_JOB_ID\", \"\"), \"continuing\": bool(RESUMING),\n"
        "         \"heartbeat_epoch\": time.time(),\n"
        "         \"heartbeat_utc\": dt.datetime.now(dt.timezone.utc).isoformat(timespec=\"seconds\"),\n"
        "         \"stable_config_sha256\": STABLE_CONFIG_HASH}, indent=2))\n"
        "\n"
        "write_heartbeat()\n"
        "_heartbeat_stop = threading.Event()\n"
        "\n"
        "def _heartbeat_loop():\n"
        '    """Restate the claim on this tree until the notebook stops."""\n'
        "    while not _heartbeat_stop.wait(RUN_HEARTBEAT_S):\n"
        "        try:\n"
        "            write_heartbeat()\n"
        "        except OSError:\n"
        "            pass\n"
        "\n"
        "_heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name=\"run-heartbeat\")\n"
        "_heartbeat_thread.start()\n"
        "print(f\"run tree claimed: {RUN_HEARTBEAT_PATH.relative_to(P1_ROOT)} restated every {RUN_HEARTBEAT_S:.0f}s by pid {os.getpid()}, so another execution continues a different run rather than this one\")\n",
        cell=ISOLATION_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_choice_is_a_knob(nb)
    _the_config_table_is_built_after_the_decision(nb)
    _the_freeze_decides_which_run_this_is(nb)
    _the_isolation_cell_takes_the_decision_as_made(nb)
    _the_tree_says_it_is_in_use(nb)
