"""The acceptance recipe: which flights are flown at which level, and how each is launched.

Levels: 1 = the package test suite; 2 = Haibin's unified CLI driven as a user would; 3 = the gate flights
compared with the authenticated baseline plus one smoke per optional capability; ``--full`` adds the 100-seed gate.
The numbers here are the team's recorded bar (decisions.md 2026-09-30) and the sign-off set of 2026-10-04.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Scene names as the launcher and the evidence folders use them.
SCENES = {
    "jwst": {"scene_source": "group1", "group1_scene_mode": "jwst"},
    "simple": {"scene_source": "simple", "group1_scene_mode": None},
    "roman": {"scene_source": "group1", "group1_scene_mode": "roman"},   # smokes only; the gate set is jwst + simple
    "jwst_eval": {"scene_source": "group1", "group1_scene_mode": "jwst_eval"},   # smokes only; G3-09 R2P evaluation scene
}
GATE_SCENES = ("jwst", "simple")
REACHABILITY_SEED = 50
DRIFT_SEEDS = {"jwst": (62, 65, 75), "simple": (75, 96, 107, 136)}
GATE_SEEDS = tuple(range(50, 150))
MAX_STEPS = 8000
ABORT_TRIGGER_STEP = 600
SURVEY_MODE = "directional"
STANDOFF_MAE_FRACTION = 0.05
COVERAGE_TARGET = 0.95

# Environment every bounded gate flight carries into sbatch/run_batch.sbatch (the wrapper forwards extra
# arguments to the launcher, which is how --set and the capability flags reach it).
FLIGHT_ENVIRONMENT = {
    "CONTINUOUS": "0", "EPISODES": "1", "MAX_STEPS": str(MAX_STEPS), "ABORT_TRIGGER_STEP": str(ABORT_TRIGGER_STEP),
    "GATE_MIN_EPISODES": "1", "REQUIRE_GREEN": "0", "RUN_CONFIG": "",
}
# The wrapper passes --set 'survey_mode="<mode>"' from the SURVEY_MODE variable (two tokens, as the launcher parses them).


def abort_injected(seed: int) -> bool:
    """The gate campaigns inject one abort at step 600 on every fifth seed: 54, 59, ..., 149."""
    return (seed - 49) % 5 == 0


@dataclass(frozen=True)
class Flight:
    """One bounded flight: a scene, a seed, whether an abort is injected, and extra launcher arguments."""

    name: str
    scene: str
    seed: int
    abort: bool = False
    extra_args: tuple[str, ...] = ()
    compare_with_baseline: bool = True
    drift_check: bool = False
    survey_mode: str = SURVEY_MODE
    max_steps: int | None = None       # None flies MAX_STEPS, read at use so tests can patch it
    gpu_slices: int | None = None      # None takes slurm.GPU_SLICES
    images: bool = False               # a visualized flight that captures; its images stay in its run directory

    @property
    def directory(self) -> str:
        return self.name


def reachability_flights() -> list[Flight]:
    """Seed 50 on both scenes: the measurement flights whose walls write the plans for the rest."""
    return [Flight(f"{scene}-{REACHABILITY_SEED:03d}", scene, REACHABILITY_SEED) for scene in GATE_SCENES]


def drift_flights() -> list[Flight]:
    """The seven seeds that once carried corridor flags; clean on the baseline, so any flag is a regression."""
    return [Flight(f"{scene}-{seed:03d}", scene, seed) for scene in GATE_SCENES for seed in DRIFT_SEEDS[scene]]


def gate_flights(scene: str) -> list[Flight]:
    """The 100-seed gate at the recorded bar on one scene (``--full``)."""
    return [Flight(f"{scene}-{seed:03d}", scene, seed, abort=abort_injected(seed)) for seed in GATE_SEEDS]


U2_EXPORT_ARGS = ("--u2-handoff",)


def u2_export_flights(scene: str) -> list[Flight]:
    """The gate's 100 seeds on one scene with the Group 2 handoff export on (``--u2-export``).

    The export records the flight without changing it (verified on main 2026-10-15: smoke-u2 and jwst-050 wrote
    identical telemetry), so a gate scene is still compared byte for byte and the dataset is provably the gate's flights.
    """
    return [Flight(f"{scene}-{seed:03d}", scene, seed, abort=abort_injected(seed), extra_args=U2_EXPORT_ARGS,
                   compare_with_baseline=scene in GATE_SCENES) for seed in GATE_SEEDS]


# The perception-gated dwell smoke (G3-08/G3-09, D-jwei-055): one visualized Scripted flight gated in shadow.
GATE_SPEC = "qualify/perception_gate_spec.json"  # relative to the package root, where run_batch.sbatch starts the launcher
GATE_STREAM = "realtime"
GATE_STEPS = 600      # the J2 arms' budget; seed 50 enters INSPECT at step 346
GATE_CADENCE = 50     # the J2 cadence: 12 captures
GATE_SLICES = 4       # D-jwei-056: the gated peak of 10976 MiB fits the 4-slice budget of 11720 MiB
# The visualized capture both flights share: the trailing --viz kit overrides the wrapper's --viz none.
GATE_CAPTURE_ARGS = ("--viz", "kit", "--exit-after-flight", "--group2-capture-every", str(GATE_CADENCE))
GATE_SMOKE = Flight("smoke-perception-gate", "jwst", REACHABILITY_SEED,
                    extra_args=(*GATE_CAPTURE_ARGS, "--perception-gate", GATE_SPEC, "--perception-stream", GATE_STREAM),
                    compare_with_baseline=False, max_steps=GATE_STEPS, gpu_slices=GATE_SLICES, images=True)
# The same flight without the gate: the shadow flight's telemetry and episode rows must equal it byte for byte, the
# harness's null control at tolerance 0 (D-jwei-046, D-jwei-048); J2's ungated peak of 9440 MiB needs the same slices.
GATE_TWIN = Flight("smoke-perception-gate-ungated", "jwst", REACHABILITY_SEED, extra_args=GATE_CAPTURE_ARGS,
                   compare_with_baseline=False, max_steps=GATE_STEPS, gpu_slices=GATE_SLICES, images=True)

# One smoke per optional capability merged 2026-10-06 (Gwen's milestones D and E); never compared with the
# baseline because each changes the flight on purpose. Each shows the path runs and records what it claims.
SMOKES = (
    Flight("smoke-valves", "jwst", 50, extra_args=("--published-thrusters",), compare_with_baseline=False),
    Flight("smoke-delays", "jwst", 54, abort=True,
           extra_args=("--observation-delay-steps", "2", "--command-delay-steps", "5"), compare_with_baseline=False),
    Flight("smoke-cw", "jwst", 50, extra_args=("--relative-motion", "cw", "--cw-orbit-period-s", "5554"),
           compare_with_baseline=False, drift_check=True),
    # Component planning is opt-in; measured completion continues in physical Hover.
    Flight("smoke-segment", "jwst", 50, extra_args=("--inspection-mode", "segment_total_nbv", "--continuous", "1"),
           compare_with_baseline=False),
    # The second pinned Group 1 scene.
    Flight("smoke-roman", "roman", 50, compare_with_baseline=False),
    # The U2 handoff export for Group 2, headless (records only, no images).
    Flight("smoke-u2", "jwst", 50, extra_args=("--u2-handoff",), compare_with_baseline=False),
    # Valve vehicle with the Scripted propellant-saving deadbands on (D.6 follow-up).
    Flight("smoke-propellant-saver", "jwst", 50, extra_args=(
        "--published-thrusters", "--set", "scripted.velocity_deadband_mps=0.002",
        "--set", "scripted.attitude_deadband_deg=1.0", "--set", "scripted.angular_rate_deadband_radps=0.002",
    ), compare_with_baseline=False),
    # C.4 close-up: scheduled at step 900, holds, then retreats to the outer orbit; zero events throughout.
    Flight("smoke-close-up", "jwst", 50, extra_args=("--close-up-at-step", "900"), compare_with_baseline=False),
    # The R2P evaluation scene: JWST v3 read in place from its pinned published version, bound and verified in Kit.
    Flight("smoke-jwst_eval", "jwst_eval", 50, compare_with_baseline=False),
    # The stop on the coverage target: jwst-050 itself, ended at the step it succeeds instead of the full budget.
    Flight("smoke-stop-on-target", "jwst", REACHABILITY_SEED, extra_args=("--stop-on-coverage-target",),
           compare_with_baseline=False),
    # The perception-gated dwell in shadow and its ungated twin: the trailing --viz kit overrides the wrapper's --viz none
    # (Isaac Lab keeps the last), so both flights capture and the gate scores its own images.
    GATE_TWIN,
    GATE_SMOKE,
)

# What each smoke must show in its recorded output (manifest mission fields and files).
SMOKE_EXPECTATIONS = {
    "smoke-valves": {"mission": {"thruster_model": "present"}, "ledger": "propellant_used"},
    "smoke-delays": {"mission": {"observation_delay_steps": 2, "command_delay_steps": 5}, "abort_success": True},
    "smoke-cw": {"mission": {"relative_motion_model": "cw"}, "drift_class_met": True},
    "smoke-segment": {"mission": {"inspection_mode": "segment_total_nbv"},
                      "surface_sample_count": 4096, "regional_artifacts": True},
    # This smoke proves integration and records incomplete visits honestly; 95% completion is judged separately.
    "smoke-roman": {"scene_mode": "roman"},
    "smoke-u2": {"u2_package": True},
    "smoke-propellant-saver": {"mission": {"thruster_model": "present"}, "ledger": "propellant_used"},
    # The close-up holds with the Hover maneuver and retreats with the Abort maneuver: both must have completed once.
    "smoke-close-up": {"mission": {"close_up_trigger_step": 900}, "episode": {"hover_completed_count": 1, "abort_completed_count": 1},
                       "abort_success": True},
    # The flight records this checkout's pin of the version the wrapper composes (interface/published_assets.json).
    "smoke-jwst_eval": {"scene_mode": "jwst_eval", "published_pins": True},
    # Ends as mission_success before the budget, on the row where the same session's jwst-050 first succeeds
    # (telemetry equal to it up to that row); see runs.stop_on_target_reasons.
    "smoke-stop-on-target": {"mission": {"stop_on_coverage_target": True}, "stop_on_target": {"reference": "jwst-050"}},
    # Shadow only; the stream and the cadence are read from the flight's own tokens (qualify/perception_gate_smoke.py).
    "smoke-perception-gate-ungated": {"ungated_twin_of": GATE_SMOKE.name},
    "smoke-perception-gate": {"perception_gate": {"enforce": False, "would_override_at_least": 1,
                                                  "ungated_twin": GATE_TWIN.name}},
}


@dataclass(frozen=True)
class Campaign:
    """A capability measured at the gate's scale: the 100 gate seeds per scene with the capability switched on.

    Campaign flights are never compared byte for byte (the capability changes the flight on purpose); the report
    compares their metrics with the reference runs of the baseline instead.
    """

    name: str
    scenes: tuple[str, ...]
    extra_args: tuple[str, ...] = ()
    survey_mode: str = SURVEY_MODE
    note: str = ""
    reference: str | None = None   # a published run folder to compare with instead of the baseline's reference runs

    def flights(self) -> list[Flight]:
        return [Flight(f"{scene}-{seed:03d}", scene, seed, abort=abort_injected(seed), extra_args=self.extra_args,
                       compare_with_baseline=False, survey_mode=self.survey_mode)
                for scene in self.scenes for seed in GATE_SEEDS]


# The eight component families of the regional inspection (segment_nbv_planner.SEGMENT_REGIONS; a test keeps them equal).
SEGMENT_REGIONS = ("mirror", "structure", "sunshield", "bus", "solar_array", "antenna", "sensor", "mli")
SEGMENT_ARGS = ("--inspection-mode", "segment_total_nbv", "--continuous", "1")


def segment_campaigns() -> dict[str, "Campaign"]:
    """Regional inspection at the gate's scale: every family alone, and all eight in one flight (merged 2026-10-16, !20).

    Regional flights run continuous, so they are never qualification-eligible and the gate's bar is shown for information
    only; the regional metrics (visits requested and completed, visit coverage, per-family sample coverage) carry the result.
    """
    note = "the regional inspection (segment NBV) of {}: visits at the 0.95 threshold, Hover on completion; continuous flight"
    campaigns = {"segment-all": Campaign("segment-all", ("jwst",), SEGMENT_ARGS, note=note.format("all eight component families in one flight"))}
    for region in SEGMENT_REGIONS:
        campaigns[f"segment-{region}"] = Campaign(f"segment-{region}", ("jwst",), (*SEGMENT_ARGS, "--segment-regions", region),
                                                  note=note.format(f"the {region} family alone"))
    return campaigns


# One campaign per optional capability or alternative configuration: `python -m launchers.run_qualify --campaign NAME`.
CAMPAIGNS = {
    "valves": Campaign("valves", ("jwst",), ("--published-thrusters",),
                       note="Group 1's published thruster valve model with the propellant ledger and reserve (Group 1 scene only)"),
    "delays": Campaign("delays", GATE_SCENES, ("--observation-delay-steps", "2", "--command-delay-steps", "5"),
                       note="comms delays: policy observations two steps late, ground commands five steps late"),
    "cw": Campaign("cw", ("jwst",), ("--relative-motion", "cw", "--cw-orbit-period-s", "5554"),
                   note="Clohessy-Wiltshire relative motion at a 5,554 s orbit period"),
    "roman": Campaign("roman", ("roman",), note="the Roman scene, Group 1's second pinned target"),
    # D.6 and C.4 (merged 2026-10-14). The propellant saver is measured against the plain valve campaign, so its
    # table answers "what do the deadbands save" rather than repeating the valve vehicle's distance from the ideal.
    "propellant-saver": Campaign(
        "propellant-saver", ("jwst",),
        ("--published-thrusters", "--set", "scripted.velocity_deadband_mps=0.002",
         "--set", "scripted.attitude_deadband_deg=1.0", "--set", "scripted.angular_rate_deadband_radps=0.002"),
        note="the valve vehicle with the propellant-saving deadbands on (D.6), against the plain valve campaign",
        reference="/data/groups/autonomous/runs/qualify/7215016_campaign-valves"),
    "coasting": Campaign(
        "coasting", ("jwst",), ("--set", "scripted.standoff_hold_band_m=0.8", "--set", "scripted.pointing_rate_feedforward=1.0"),
        note="the coasting orbit: hold band 0.8 m and full sightline-rate feedforward (D.6 follow-up)"),
    "close-up": Campaign("close-up", ("jwst",), ("--close-up-at-step", "900"),
                         note="a close-up inspection scheduled at step 900 with hold and retreat (C.4)"),
    # Every merged constraint at once, valve model included. Measured 2026-10-15: not flyable at the gate's budget (the
    # valve vehicle's 0.0246 m/s authority is below the CW drift speed at standoff range, every flight left max range).
    # Kept as the data point it is; the team's recorded D.6 acceptance set is Gwen's to define.
    "all-constraints-with-valves": Campaign(
        "all-constraints-with-valves", ("jwst",),
        ("--published-thrusters", "--observation-delay-steps", "2", "--command-delay-steps", "5",
         "--relative-motion", "cw", "--cw-orbit-period-s", "5554",
         "--set", "scripted.velocity_deadband_mps=0.002", "--set", "scripted.attitude_deadband_deg=1.0",
         "--set", "scripted.angular_rate_deadband_radps=0.002",
         "--set", "scripted.standoff_hold_band_m=0.8", "--set", "scripted.pointing_rate_feedforward=1.0"),
        note="every merged constraint on at once, valve model included: valves, comms delays, CW motion, deadbands, coasting "
             "(measured infeasible at the gate's budget on 2026-10-15; not the recorded D.6 set)"),
    **segment_campaigns(),
}


@dataclass(frozen=True)
class CaptureSmoke:
    """One short streamed capture flight, judged through the deliveries Group 2 receives (qualify/capture.py).

    Images exist only on streamed flights, which the gate's batch flights never are; this smoke is the only part of a
    qualification that exercises the image path: the capture worker, both delivery options, the exporter and the
    validators the deliveries ship, and the time per saved pair.
    """

    name: str = "smoke-capture"
    scene: str = "jwst"
    seed: int = REACHABILITY_SEED
    steps: int = 400
    cadence: int = 10
    option: str = "both"
    u2_handoff: bool = True
    gpu_slices: int = 2
    gpu_minutes: int = 45

    @property
    def directory(self) -> str:
        return self.name

    @property
    def pairs(self) -> int:
        return self.steps // self.cadence


CAPTURE_SMOKE = CaptureSmoke()


@dataclass(frozen=True)
class Level:
    """What a level runs; higher levels include the lower ones."""

    number: int
    tests: bool = False
    cli: bool = False
    flights: tuple[Flight, ...] = field(default_factory=tuple)
    smokes: tuple[Flight, ...] = field(default_factory=tuple)
    capture: CaptureSmoke | None = None


def level(number: int, *, full: bool = False) -> Level:
    """Build the flight list for a level; ``full`` adds the 100-seed gate on both scenes to level 3."""
    if number not in (1, 2, 3):
        raise ValueError("level must be 1, 2 or 3")
    flights: list[Flight] = []
    smokes: tuple[Flight, ...] = ()
    if number >= 3:
        flights = reachability_flights() + drift_flights()
        if full:
            seen = {f.name for f in flights}
            flights += [f for scene in GATE_SCENES for f in gate_flights(scene) if f.name not in seen]
        smokes = SMOKES
    return Level(number, tests=number >= 1, cli=number >= 2, flights=tuple(flights), smokes=smokes,
                 capture=CAPTURE_SMOKE if number >= 3 else None)
