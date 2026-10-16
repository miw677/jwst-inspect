"""The acceptance recipe: which flights are flown at which level, and how each is launched.

Levels: 1 = the package test suite; 2 = Haibin's unified CLI driven as a user would; 3 = the gate flights
compared byte for byte with the baseline plus one smoke per optional capability; ``--full`` adds the 100-seed gate.
The numbers here are the team's recorded bar (decisions.md 2026-09-30) and the sign-off set of 2026-10-04.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Scene names as the launcher and the evidence folders use them.
SCENES = {
    "jwst": {"scene_source": "group1", "group1_scene_mode": "jwst"},
    "simple": {"scene_source": "simple", "group1_scene_mode": None},
    "roman": {"scene_source": "group1", "group1_scene_mode": "roman"},   # smokes only; the gate set is jwst + simple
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
    max_steps: int = 0                      # 0 = the recipe's MAX_STEPS
    features: tuple[str, ...] = ()          # matrix flights: the optional features switched on

    @property
    def directory(self) -> str:
        return self.name

    @property
    def steps(self) -> int:
        return self.max_steps or MAX_STEPS


def reachability_flights() -> list[Flight]:
    """Seed 50 on both scenes: the measurement flights whose walls write the plans for the rest."""
    return [Flight(f"{scene}-{REACHABILITY_SEED:03d}", scene, REACHABILITY_SEED) for scene in GATE_SCENES]


def drift_flights() -> list[Flight]:
    """The seven seeds that once carried corridor flags; clean on the baseline, so any flag is a regression."""
    return [Flight(f"{scene}-{seed:03d}", scene, seed) for scene in GATE_SCENES for seed in DRIFT_SEEDS[scene]]


def gate_flights(scene: str) -> list[Flight]:
    """The 100-seed gate at the recorded bar on one scene (``--full``)."""
    return [Flight(f"{scene}-{seed:03d}", scene, seed, abort=abort_injected(seed)) for seed in GATE_SEEDS]


# One smoke per optional capability merged 2026-10-06 (Gwen's milestones D and E); never compared with the
# baseline because each changes the flight on purpose. Each shows the path runs and records what it claims.
SMOKES = (
    Flight("smoke-valves", "jwst", 50, extra_args=("--published-thrusters",), compare_with_baseline=False),
    Flight("smoke-delays", "jwst", 54, abort=True,
           extra_args=("--observation-delay-steps", "2", "--command-delay-steps", "5"), compare_with_baseline=False),
    Flight("smoke-cw", "jwst", 50, extra_args=("--relative-motion", "cw", "--cw-orbit-period-s", "5554"),
           compare_with_baseline=False, drift_check=True),
    # The survey mode Dashboard and CLI users get by default (the gate flies directional explicitly).
    Flight("smoke-regions", "jwst", 50, compare_with_baseline=False, survey_mode="regions"),
    # The second pinned Group 1 scene.
    Flight("smoke-roman", "roman", 50, compare_with_baseline=False),
    # The U2 handoff export for Group 2, headless (records only, no images).
    Flight("smoke-u2", "jwst", 50, extra_args=("--u2-handoff",), compare_with_baseline=False),
    # C.4 close-up: scheduled at step 900, holds, then retreats to the outer orbit; zero events throughout.
    Flight("smoke-close-up", "jwst", 50, extra_args=("--close-up-at-step", "900"), compare_with_baseline=False),
)

# What each smoke must show in its recorded output (manifest mission fields and files).
SMOKE_EXPECTATIONS = {
    "smoke-valves": {"mission": {"thruster_model": "present"}, "ledger": "propellant_used"},
    "smoke-delays": {"mission": {"observation_delay_steps": 2, "command_delay_steps": 5}, "abort_success": True},
    "smoke-cw": {"mission": {"relative_motion_model": "cw"}, "drift_class_met": True},
    "smoke-regions": {"mission": {"survey_mode": "regions"}},   # coverage reported, not yet a bar (first flights decide)
    "smoke-roman": {"scene_mode": "roman"},
    "smoke-u2": {"u2_package": True},
    # The close-up holds with the Hover maneuver and retreats with the Abort maneuver: both must have completed once, and the flight must then have returned to inspection on its own.
    "smoke-close-up": {"mission": {"close_up_trigger_step": 900}, "episode": {"hover_completed_count": 1, "abort_completed_count": 1, "return_to_inspect_count": 1},
                       "abort_success": True},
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


# One campaign per optional capability or alternative configuration: `python -m launchers.run_qualify --campaign NAME`.
CAMPAIGNS = {
    "valves": Campaign("valves", ("jwst",), ("--published-thrusters",),
                       note="Group 1's published thruster valve model with the propellant ledger and reserve (Group 1 scene only)"),
    "delays": Campaign("delays", GATE_SCENES, ("--observation-delay-steps", "2", "--command-delay-steps", "5"),
                       note="comms delays: policy observations two steps late, ground commands five steps late"),
    "cw": Campaign("cw", ("jwst",), ("--relative-motion", "cw", "--cw-orbit-period-s", "5554"),
                   note="Clohessy-Wiltshire relative motion at a 5,554 s orbit period"),
    "regions": Campaign("regions", GATE_SCENES, survey_mode="regions",
                        note="the regions survey mode, which Dashboard and CLI users get by default"),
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
}


@dataclass(frozen=True)
class Feature:
    """One optional flight capability as the variation matrix switches it on."""

    name: str
    extra_args: tuple[str, ...] = ()
    survey_mode: str | None = None
    note: str = ""


# The variation matrix (`--matrix`): every combination of these features, each combination flown on a nominal seed
# and on a seed with the injected abort, judged on what each feature must achieve with all the others on. A new
# optional feature joins this list in the merge request that adds it (CLAUDE.md, "every variation turned on").
MATRIX_FEATURES = (
    Feature("valves", ("--published-thrusters",), note="Group 1's valve model, its propellant ledger and the 0.25 reserve"),
    Feature("delays", ("--observation-delay-steps", "2", "--command-delay-steps", "5"), note="comms delays"),
    Feature("cw", ("--relative-motion", "cw", "--cw-orbit-period-s", "5554"), note="Clohessy-Wiltshire relative motion"),
    Feature("feedforward", ("--set", "scripted.pointing_rate_feedforward=1.0",),
            note="pointing-rate feedforward: the body turns with the sightline"),
    Feature("close_up", ("--close-up-at-step", "900"), note="C.4 close-up scheduled at step 900"),
    Feature("regions", survey_mode="regions", note="the regions survey"),
)
# Combinations the matrix does not fly, with the reason (a team decision; the flights are not supported, not hidden).
MATRIX_EXCLUDED = {
    frozenset({"valves", "cw"}): "dropped 2026-10-16: at the JWST orbit period (5,554 s) the CW drift (~1.4e-4 m/s^2) "
                                 "exceeds what the published valves can hold (~0.8e-4 m/s^2); every such flight left "
                                 "the range limit within ~3,700 steps",
}
MATRIX_SCENE = "jwst"                         # the valve model exists only on the Group 1 vehicle
MATRIX_SEEDS = ((50, False), (54, True))      # a nominal gate seed and the first gate seed with the injected abort
# The valve vehicle needs far longer than the ideal one: 25 mN valves on 162 kg (about 8e-5 m/s^2). Measured on
# gwen-sarapata/optional-features-followups, seeds 50 and 54 (2026-10-15, 200,000-step flights, zero safety events):
# the nominal flight starts inspecting near step 7,100 and reaches 0.95 coverage at 14,004 s (step 140,044; 0.992 at
# the end); the abort injected at the first inspection step completes 858 s after it (near step 16,400). Flights that
# must reach the coverage target get VALVE_MAX_STEPS, 1.5 x the measured need; flights that end in the holding orbit
# (an injected abort, or the close-up's retreat) get VALVE_MANEUVER_STEPS, over twice what they need. Ideal-actuation
# flights keep the gate's MAX_STEPS.
VALVE_MAX_STEPS = 210_000
VALVE_MANEUVER_STEPS = 40_000
# A nominal valve close-up flight also returns to inspection and must still reach the target: the inspection budget
# plus the close-up's own excursion (hold, retreat, return), sized like the abort-ending flights.
VALVE_CLOSE_UP_STEPS = VALVE_MAX_STEPS + VALVE_MANEUVER_STEPS


def matrix_steps(features: tuple[str, ...], abort: bool) -> int:
    """The step budget of one matrix flight (0 = the gate's MAX_STEPS)."""
    if "valves" not in features:
        return 0
    if abort:
        return VALVE_MANEUVER_STEPS
    return VALVE_CLOSE_UP_STEPS if "close_up" in features else VALVE_MAX_STEPS


def matrix_flights(features: tuple[Feature, ...] | None = None) -> list[Flight]:
    """Every subset of ``features`` (default MATRIX_FEATURES) on each matrix seed, the empty one included, in a fixed
    order, except the combinations in MATRIX_EXCLUDED."""
    from itertools import combinations

    features = MATRIX_FEATURES if features is None else features
    flights = []
    for size in range(len(features) + 1):
        for subset in combinations(features, size):
            names = tuple(f.name for f in subset)
            if any(excluded <= set(names) for excluded in MATRIX_EXCLUDED):
                continue
            args = tuple(token for f in subset for token in f.extra_args)
            survey = next((f.survey_mode for f in subset if f.survey_mode), SURVEY_MODE)
            for seed, abort in MATRIX_SEEDS:
                flights.append(Flight(f"matrix-{'+'.join(names) or 'none'}-{seed:03d}", MATRIX_SCENE, seed, abort=abort,
                                      extra_args=args, compare_with_baseline=False, survey_mode=survey,
                                      max_steps=matrix_steps(names, abort), features=names))
    return flights


@dataclass(frozen=True)
class Level:
    """What a level runs; higher levels include the lower ones."""

    number: int
    tests: bool = False
    cli: bool = False
    flights: tuple[Flight, ...] = field(default_factory=tuple)
    smokes: tuple[Flight, ...] = field(default_factory=tuple)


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
    return Level(number, tests=number >= 1, cli=number >= 2, flights=tuple(flights), smokes=smokes)
