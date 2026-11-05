"""The LWIR Sensor window's fast path computes what the inverting path computes: the split lag-and-noise and inversion kernels reproduce the fused kernel bit for bit, and colouring a frame from its radiance picks the table entry the inverted apparent temperature picks."""

from __future__ import annotations

import numpy as np
import warp as wp

from dtlib import lwir_sensor as ls
from dtlib import lwir_view as lv

DEVICE = "cpu"
N, WIDTH = 4096, 64
BAND_M, NODES = (8e-6, 14e-6), 64
T_MIN, T_MAX, ITERS = 3.0, 2000.0, 64


def frame_inputs():
    """A lagged and noised band-radiance frame over a temperature ramp that runs past both ends of the inversion bracket."""
    lam, wgt = ls.gauss_legendre(BAND_M, NODES)
    temps = np.linspace(1.0, 2500.0, N)
    # the band radiance of the coldest ramp temperatures underflows to zero, its true limit
    with np.errstate(over="ignore"):
        sig = np.array([np.sum(wgt * ls.C1 / lam**5 / np.expm1(ls.C2 / (lam * t))) for t in temps])
    state = sig * 0.97
    rng = np.random.default_rng(50)
    col, row = rng.normal(0.0, 1e-3, WIDTH), rng.normal(0.0, 1e-3, N // WIDTH)
    w = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=wp.float64, device=DEVICE)  # noqa: E731
    return {"sig": w(sig), "state": state, "col": w(col), "row": w(row), "lam": w(lam), "wgt": w(wgt)}


def test_split_kernels_reproduce_the_fused_step_bit_for_bit() -> None:
    x = frame_inputs()
    args = (wp.float64(0.3), wp.float64(2e-3), 50, 7)
    fused_state, split_state = (wp.array(x["state"], dtype=wp.float64, device=DEVICE) for _ in range(2))
    noisy_a, apparent_a = wp.empty(N, dtype=wp.float64, device=DEVICE), wp.empty(N, dtype=wp.float64, device=DEVICE)
    clamped_a = wp.zeros(2, dtype=wp.int32, device=DEVICE)
    inversion = (wp.float64(1.0), x["lam"], x["wgt"], wp.float64(ls.C1), wp.float64(ls.C2), wp.float64(T_MIN), wp.float64(T_MAX), ITERS)
    wp.launch(ls._lag_noise_invert, dim=N, inputs=[x["sig"], fused_state, *args, x["col"], x["row"], WIDTH, *inversion], outputs=[noisy_a, apparent_a, clamped_a], device=DEVICE)
    noisy_b, apparent_b = wp.empty(N, dtype=wp.float64, device=DEVICE), wp.empty(N, dtype=wp.float64, device=DEVICE)
    clamped_b = wp.zeros(2, dtype=wp.int32, device=DEVICE)
    wp.launch(ls._lag_noise, dim=N, inputs=[x["sig"], split_state, *args, x["col"], x["row"], WIDTH], outputs=[noisy_b], device=DEVICE)
    wp.launch(ls._invert, dim=N, inputs=[noisy_b, *inversion], outputs=[apparent_b, clamped_b], device=DEVICE)
    assert np.array_equal(noisy_a.numpy(), noisy_b.numpy())
    assert np.array_equal(apparent_a.numpy(), apparent_b.numpy())
    assert np.array_equal(clamped_a.numpy(), clamped_b.numpy()) and clamped_a.numpy().min() > 0
    assert np.array_equal(fused_state.numpy(), split_state.numpy())


def test_radiance_colouring_picks_the_inverted_temperatures_entry() -> None:
    x = frame_inputs()
    size, (lo_k, hi_k) = 256, (40.0, 600.0)
    noisy = x["sig"]
    apparent, clamped = wp.empty(N, dtype=wp.float64, device=DEVICE), wp.zeros(2, dtype=wp.int32, device=DEVICE)
    wp.launch(ls._invert, dim=N, inputs=[noisy, wp.float64(1.0), x["lam"], x["wgt"], wp.float64(ls.C1), wp.float64(ls.C2), wp.float64(T_MIN), wp.float64(T_MAX), ITERS],
              outputs=[apparent, clamped], device=DEVICE)
    edge_k = lo_k + np.arange(1, size, dtype=np.float64) * (hi_k - lo_k) / (size - 1)
    temps = wp.array(np.r_[edge_k, T_MIN, T_MAX], dtype=wp.float64, device=DEVICE)
    bands = wp.empty(len(edge_k) + 2, dtype=wp.float64, device=DEVICE)
    wp.launch(lv._band_at, dim=len(edge_k) + 2, inputs=[temps, x["lam"], x["wgt"], wp.float64(ls.C1), wp.float64(ls.C2)], outputs=[bands], device=DEVICE)
    host = bands.numpy()
    table = wp.array(lv.lut(size), dtype=wp.vec3, device=DEVICE)
    unknown, first = wp.zeros(N, dtype=float, device=DEVICE), wp.zeros(N, dtype=wp.int32, device=DEVICE)
    via_t, via_l = wp.empty(N, dtype=wp.vec4, device=DEVICE), wp.empty(N, dtype=wp.vec4, device=DEVICE)
    wp.launch(lv._colour, dim=N, inputs=[apparent, unknown, first, table, lo_k, hi_k, WIDTH, 6, 0.5], outputs=[via_t], device=DEVICE)
    wp.launch(lv._colour_radiance, dim=N, inputs=[noisy, wp.float64(1.0), wp.array(host[:-2], dtype=wp.float64, device=DEVICE), wp.float64(host[-2]), wp.float64(host[-1]), T_MIN, T_MAX,
                                                  unknown, first, table, lo_k, hi_k, WIDTH, 6, 0.5], outputs=[via_l], device=DEVICE)
    differ = np.any(via_t.numpy() != via_l.numpy(), axis=1)
    # _colour bins in float32, so only a temperature within float32 rounding of a bin edge may land one entry apart
    near_edge = np.min(np.abs(apparent.numpy()[:, None] - edge_k[None, :]), axis=1) < 1e-4 * hi_k
    assert not np.any(differ & ~near_edge), int((differ & ~near_edge).sum())
