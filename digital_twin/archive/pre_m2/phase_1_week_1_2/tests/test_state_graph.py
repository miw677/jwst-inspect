"""The canonical state graph, run against synthetic states and rows.

Section 11.3 of the notebook derives the release-required mapping from the state rows, checks it against
the ratified policy string, links each state to the acceptance rows that evidence it, and refuses the
combinations that the technical review found shipping: a required state missing from the graph, a release
row failing underneath a state that reads pass, a release row that evidences nothing, an experiment
advancing on a state the gate scores as failing. Those are the four fail-open shapes, and each one gets a
test that constructs it and requires the notebook's own block to reject it.

The block is executed as source pulled out of the notebook, in a namespace this test builds, so what is
tested is the shipped assertion text rather than a paraphrase of it.
"""
from __future__ import annotations

import pytest

import nbsource

GRAPH_START = "# The graph is the authority."
GRAPH_END = "notebook_side_open = ["


@pytest.fixture(scope="module")
def graph_source():
    """The graph-and-assertions block from section 11.3, up to the release row it appends."""
    return nbsource.block(GRAPH_START, GRAPH_START, GRAPH_END)


def base_world():
    """A minimal consistent world: two required states, one packaging state, one row, one experiment."""
    state_vector = [
        {"state": "g1_01_conversion", "required": "g1_01_conversion_pass", "decided_by": "notebook",
         "value": "g1_01_conversion_pass", "evidence": "every required map converted"},
        {"state": "frame_mapping", "required": "frame_mapping_verified", "decided_by": "notebook",
         "value": "frame_mapping_verified", "evidence": "measured from the geometry"},
        {"state": "contract_rules", "value": "contract_rules_pass", "evidence": "no hard failure outside the allowlist"},
    ]
    acceptance_rows = [
        {"id": "W2-A", "tier": "release", "status": "pass"},
        {"id": "W2-F", "tier": "release", "status": "pass"},
        {"id": "W2-B", "tier": "evidence_only", "status": "pass"},
    ]
    experiments = [{"id": "E1", "decision": "advance", "deciding_states": {"g1_01_conversion": "g1_01_conversion_pass"}}]
    return {
        "STATE_VECTOR": state_vector,
        "acceptance_rows": acceptance_rows,
        "experiments": experiments,
        "MEASURED_STATE_VALUES": {"g1_01_conversion": "g1_01_conversion_pass", "contract_rules": "contract_rules_pass"},
        # The block appends the three states packaging decides, so a world that runs it must ratify those too.
        "RELEASE_REQUIRED_STATES": ("g1_01_conversion=g1_01_conversion_pass;frame_mapping=frame_mapping_verified;"
                                    "artifact_registry_coverage=artifact_registry_coverage_pass;mlflow=mlflow_closed;package=package_verified"),
        "PACKAGING_DECIDED_STATES": "artifact_registry_coverage,mlflow,package",
        "REGISTRY_COVERAGE_FLOOR": 1.0,
        "dframe": lambda path, data: list(data),
        "STATE_ROWS_OVERRIDE": {"g1_01_conversion": ["W2-A"], "frame_mapping": ["W2-F"], "contract_rules": ["W2-B"]},
    }


def run_graph(graph_source, world):
    """Execute the notebook's graph block over one world, with the shipped STATE_ROWS replaced by the world's."""
    namespace = dict(world)
    # The shipped STATE_ROWS names this project's real rows; a synthetic world supplies its own, and the
    # substitution is textual so every assertion below it is the shipped one.
    source = graph_source
    start = source.index("STATE_ROWS = {")
    end = source.index("}", source.index("\n", start)) + 1
    source = source[:start] + "STATE_ROWS = STATE_ROWS_OVERRIDE" + source[end:]
    exec(compile(source, "<state graph>", "exec"), namespace)
    return namespace


def test_a_consistent_world_passes_and_derives_the_policy(graph_source):
    """The derived mapping must equal the ratified policy, and the packaging rows must come out deferred."""
    ns = run_graph(graph_source, base_world())
    assert ns["RELEASE_REQUIRED"] == {"g1_01_conversion": "g1_01_conversion_pass",
                                      "frame_mapping": "frame_mapping_verified",
                                      "artifact_registry_coverage": "artifact_registry_coverage_pass",
                                      "mlflow": "mlflow_closed",
                                      "package": "package_verified"}
    assert ns["PACKAGING_DECIDED"] == ["artifact_registry_coverage", "mlflow", "package"]
    assert ns["_measured_states"]["package"] == "not_evaluated_in_notebook"


def test_a_requirement_dropped_from_the_rows_fails(graph_source):
    """Deleting the required field from a row must not quietly drop the requirement."""
    world = base_world()
    del world["STATE_VECTOR"][1]["required"]
    with pytest.raises(AssertionError, match="disagree with the ratified RELEASE_REQUIRED_STATES"):
        run_graph(graph_source, world)


def test_a_requirement_added_only_to_the_policy_fails(graph_source):
    """And adding one to the policy string alone must fail too, in the same assertion."""
    world = base_world()
    world["RELEASE_REQUIRED_STATES"] += ";scale_validation=scale_validation_pass"
    with pytest.raises(AssertionError, match="only in the policy"):
        run_graph(graph_source, world)


def test_a_failing_release_row_under_a_passing_state_fails(graph_source):
    """The fail-open shape: the row that evidences a state failed, and the state still reads pass."""
    world = base_world()
    world["acceptance_rows"][0]["status"] = "fail"
    with pytest.raises(AssertionError, match="while the release row W2-A that evidences it failed"):
        run_graph(graph_source, world)


def test_a_release_row_evidencing_nothing_fails(graph_source):
    """A release bar whose failure could not block anything is not a bar."""
    world = base_world()
    world["acceptance_rows"].append({"id": "W2-Z", "tier": "release", "status": "pass"})
    with pytest.raises(AssertionError, match="W2-Z evidences no state"):
        run_graph(graph_source, world)


def test_a_state_row_naming_a_row_that_does_not_exist_fails(graph_source):
    """A dangling evidence link is a claim about a row nobody built."""
    world = base_world()
    world["STATE_ROWS_OVERRIDE"]["frame_mapping"] = ["W2-QQ"]
    with pytest.raises(AssertionError, match="acceptance row W2-QQ, which does not exist"):
        run_graph(graph_source, world)


def test_an_experiment_advancing_on_a_failing_state_fails(graph_source):
    """An experiment cannot advance on a state the gate scores as failing."""
    world = base_world()
    world["STATE_VECTOR"][0]["value"] = "g1_01_conversion_fail"
    world["MEASURED_STATE_VALUES"]["g1_01_conversion"] = "g1_01_conversion_fail"
    world["acceptance_rows"][0]["status"] = "fail"
    with pytest.raises(AssertionError, match="E1 advances while g1_01_conversion reads"):
        run_graph(graph_source, world)


def test_an_experiment_naming_an_unknown_state_fails(graph_source):
    """A deciding state the graph does not carry cannot be checked, so it must not be accepted."""
    world = base_world()
    world["experiments"][0]["deciding_states"] = {"invented_state": "invented_pass"}
    with pytest.raises(AssertionError, match="decides on state invented_state, which the graph does not carry"):
        run_graph(graph_source, world)


def test_section_10_and_the_graph_must_agree_on_every_state_value(graph_source):
    """The state values computed in section 10 are the ones the graph rows must carry."""
    world = base_world()
    world["MEASURED_STATE_VALUES"]["contract_rules"] = "contract_rules_fail"
    with pytest.raises(AssertionError, match="decided as contract_rules_fail in section 10"):
        run_graph(graph_source, world)


def test_a_duplicate_state_row_fails(graph_source):
    """Two rows for one state means one of them is invisible to the gate."""
    world = base_world()
    world["STATE_VECTOR"].append(dict(world["STATE_VECTOR"][0]))
    with pytest.raises(AssertionError, match="duplicate state row"):
        run_graph(graph_source, world)


def test_a_state_row_without_evidence_fails(graph_source):
    """Every state says what it is measured from; a row with no evidence is an opinion."""
    world = base_world()
    world["STATE_VECTOR"][2]["evidence"] = ""
    with pytest.raises(AssertionError, match="state row.*with no evidence"):
        run_graph(graph_source, world)


def test_the_release_row_is_appended_and_names_what_is_open(graph_source):
    """The notebook never declares a release: it records pending-packaging, or not-approved with the open states."""
    tail = nbsource.block(GRAPH_START, "notebook_side_open = [", "# One authoritative result object")
    ns = run_graph(graph_source, base_world())
    exec(compile(tail, "<release row>", "exec"), ns)
    assert ns["phase1_states"]["release"] == "release_pending_package_verification"
    assert "package" not in ns["notebook_side_open"], "a packaging-decided state must not hold the notebook-side list open"
    assert "state-to-row evidence links" in ns["state_graph_summary"]

    world = base_world()
    world["STATE_VECTOR"][1]["value"] = "frame_mapping_failed"
    world["acceptance_rows"][1]["status"] = "fail"
    ns2 = run_graph(graph_source, world)
    exec(compile(tail, "<release row>", "exec"), ns2)
    assert ns2["phase1_states"]["release"] == "release_not_approved"
    assert ns2["notebook_side_open"] == ["frame_mapping"]
