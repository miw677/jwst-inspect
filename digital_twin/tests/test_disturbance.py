"""Disturbance generators: imbalance scaling, seeded arrivals, and the impulse random walk."""

import numpy as np

from dtlib import disturbance


def test_wheel_imbalance_amplitude_scales_with_rate_squared():
    times = np.linspace(0.0, 10.0, 20000)
    rates = (10.0, 20.0, 40.0)
    rms = [float(np.sqrt((disturbance.wheel_imbalance_force(times, np.full_like(times, rate), 1e-5) ** 2).sum(axis=1).mean())) for rate in rates]
    exponent = disturbance.amplitude_scaling_exponent(np.array(rates), np.array(rms))
    assert abs(exponent - 2.0) < 1e-6


def test_wheel_imbalance_tone_sits_at_spin_frequency():
    times = np.linspace(0.0, 8.0, 4096)
    force = disturbance.wheel_imbalance_force(times, np.full_like(times, 12.0), 1e-5)
    spectrum = np.abs(np.fft.rfft(force[:, 0]))
    frequencies = np.fft.rfftfreq(len(times), times[1] - times[0])
    assert abs(frequencies[int(np.argmax(spectrum[1:])) + 1] - 12.0) < 0.2


def test_micrometeoroid_events_are_seeded_and_poisson_scaled():
    first = disturbance.micrometeoroid_events(rate_per_s=0.05, duration_s=2000.0, mass_kg=1e-9, speed_m_s=2e4, lever_m=3.0, seed=50)
    second = disturbance.micrometeoroid_events(rate_per_s=0.05, duration_s=2000.0, mass_kg=1e-9, speed_m_s=2e4, lever_m=3.0, seed=50)
    assert first["count"] == second["count"]
    assert np.allclose(first["times_s"], second["times_s"])
    expectation = 0.05 * 2000.0
    assert abs(first["count"] - expectation) < 5.0 * np.sqrt(expectation)


def test_rate_random_walk_steps_at_events_and_accumulates():
    events = {"times_s": np.array([10.0, 20.0]), "torque_impulses_nms": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])}
    omega = disturbance.rate_random_walk(events, inertia_kg_m2=np.diag([100.0, 100.0, 100.0]), duration_s=30.0, samples=31)
    assert np.isclose(omega[5, 0], 0.0)
    assert np.isclose(omega[15, 0], 0.01)
    assert np.isclose(omega[-1, 0], 0.02)
