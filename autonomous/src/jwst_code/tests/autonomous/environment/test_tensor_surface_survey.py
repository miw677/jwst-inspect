"""CPU-reference comparisons for the optional native tensor survey backend."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.surface_survey import TriangleVisibility, SurfaceSurvey, TensorSurfaceSurvey
from tests.autonomous.environment.test_surface_survey import geometry


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    pytest.importorskip("warp")
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_float64_bvh_matches_reference_segments(device):
    from autonomous.environment.surface_visibility_gpu import TensorTriangleVisibility

    rng = np.random.default_rng(274)
    triangles = rng.normal(size=(121, 3, 3)) * 3
    tree = TriangleVisibility(triangles)
    origins = np.concatenate((rng.normal(size=(8, 3)) * 5, triangles[0]))
    targets = np.concatenate((rng.normal(size=(300, 3)) * 5, triangles[0]))
    eligible = rng.random((len(origins), len(targets))) > .1
    expected = np.stack([tree.clear(origin, targets) for origin in origins]) & eligible
    actual = TensorTriangleVisibility(tree, device).clear(torch.tensor(origins, device=device),
        torch.tensor(targets, device=device), torch.tensor(eligible, device=device))
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("target", ["whole", "mirror", "sunshield"])
def test_optical_coverage_goals_and_reset_match_cpu(device, target):
    cfg = replace(FreeFlyerConfig(), inspection_target=target)
    g = geometry(occluded=target == "whole")
    reference = SurfaceSurvey(g, cfg, 3)
    actual = TensorSurfaceSurvey(g, cfg, 3, device)
    phases = np.array([2, 7, 2])
    rotations = np.repeat(np.eye(3)[None], 3, axis=0)
    positions = np.array([[0., 0., 4.], [1., 0., 4.], [-1., 0., 4.]])
    for step in range(6):
        times = np.full(3, step * .5)
        reference.observe(positions, rotations, phases, times)
        actual.observe(*[torch.tensor(v, device=device) for v in (positions, rotations, phases, times)])
        np.testing.assert_array_equal(actual.covered.cpu(), reference.covered)
        np.testing.assert_allclose(actual.fractions().cpu(), reference.fractions(), atol=1e-14)
        reference.plan(positions, phases, np.ones(3))
        actual.plan(torch.tensor(positions, device=device), torch.tensor(phases, device=device),
                    torch.ones(3, device=device))
        np.testing.assert_array_equal(actual.goal.cpu(), reference.goal)
        np.testing.assert_array_equal(actual.attempted.cpu(), reference.attempted)
        reference.goal_age_s[:] = 120
        actual.goal_age_s[:] = 120
    reference.reset([1])
    actual.reset(torch.tensor([1], device=device))
    np.testing.assert_array_equal(actual.covered.cpu(), reference.covered)
    np.testing.assert_array_equal(actual.goal.cpu(), reference.goal)
