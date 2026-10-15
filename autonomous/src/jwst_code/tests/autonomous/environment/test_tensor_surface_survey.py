"""CPU-reference comparisons for the optional native tensor survey backend."""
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


@pytest.mark.parametrize("occluded", [False, True])
def test_optical_coverage_and_reset_match_cpu(device, occluded):
    cfg = FreeFlyerConfig()
    g = geometry(occluded=occluded)
    reference = SurfaceSurvey(g, cfg, 3)
    actual = TensorSurfaceSurvey(g, cfg, 3, device)
    phases = np.array([2, 7, 2])
    rotations = np.repeat(np.eye(3)[None], 3, axis=0)
    positions = np.array([[0., 0., 4.], [1., 0., 4.], [-1., 0., 4.]])
    for step in range(6):
        times = np.full(3, step * .5)
        requested = np.zeros_like(reference.covered) if step < 2 else np.ones_like(reference.covered)
        expected_observed = reference.observe(positions, rotations, phases, times, requested=requested)
        observed = actual.observe(*[torch.tensor(v, device=device) for v in (positions, rotations, phases, times)],
                                  requested=torch.tensor(requested, device=device))
        np.testing.assert_array_equal(observed.cpu(), expected_observed)
        if step % 2:
            assert not observed.any()  # Repeat requests do not bypass the shared measurement cadence.
        np.testing.assert_array_equal(actual.covered.cpu(), reference.covered)
        np.testing.assert_allclose(actual.fractions().cpu(), reference.fractions(), atol=1e-14)
    reference.reset([1])
    actual.reset(torch.tensor([1], device=device))
    np.testing.assert_array_equal(actual.covered.cpu(), reference.covered)
