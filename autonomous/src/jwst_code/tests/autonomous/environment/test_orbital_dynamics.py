"""Relative force calculation checked against direct long-double gravity and an independent RK4."""
from dataclasses import replace

import numpy as np
import pytest

from autonomous.environment.orbital_dynamics import differential_gravity
from autonomous.environment.orbital_dynamics import solar_radiation_wrench


def test_radiation_pressure_geometry_torque_and_eclipse():
    """At one AU, a one-pascal flux gives an analytical force and COM torque on a rectangular body."""
    constants = dict(center_of_mass_body_m=[0, 0, 0], pressure_center_body_m=[0, 1, 0],
                     projected_areas_m2=[2, 3, 4], illumination=1., reflectivity=1.,
                     solar_irradiance_w_m2=300., speed_of_light_m_s=300., astronomical_unit_m=100.)
    force, torque = solar_radiation_wrench([100., 0, 0], np.eye(3), **constants)
    np.testing.assert_allclose(force, [2., 0, 0])
    np.testing.assert_allclose(torque, [0, 0, -2.])
    # Distance doubles while geometry stays fixed: pressure is a quarter as large.
    farther, _ = solar_radiation_wrench([200., 0, 0], np.eye(3), **constants)
    np.testing.assert_allclose(farther, [0.5, 0, 0])
    dark_force, dark_torque = solar_radiation_wrench([100., 0, 0], np.eye(3), **{**constants, 'illumination': 0.})
    np.testing.assert_allclose(dark_force, [0, 0, 0])
    np.testing.assert_allclose(dark_torque, [0, 0, 0])
    # A 90-degree body rotation exposes the 3 m² face and aligns the pressure arm with the force.
    rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    rotated_force, rotated_torque = solar_radiation_wrench([100., 0, 0], rotation, **constants)
    np.testing.assert_allclose(rotated_force, [3., 0, 0])
    np.testing.assert_allclose(rotated_torque, [0, 0, 0])
from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.behavior_cloning.bc_model import mission_contract
from interface.run_config import defaults, validate_config


def test_relative_gravity_matches_independent_subtraction():
    sources = np.array([[1.5e11, 2e10, 0], [-1.5e9, 0, 0], [-1.2e9, 2e8, 1e8]], dtype=np.longdouble)
    gm = np.array([1.3271244e20, 3.9860044e14, 4.9048695e12], dtype=np.longdouble)
    for point in ([0., 0., 0.], [35., 5., -10.], [-20., 18., 12.]):
        relative = np.array(point, dtype=np.longdouble)
        direct = np.sum(gm[:, None] * ((sources-relative) / np.sqrt(np.sum((sources-relative)**2, axis=1))[:, None]**3
                                      - sources / np.sqrt(np.sum(sources**2, axis=1))[:, None]**3), axis=0)
        np.testing.assert_allclose(differential_gravity(point, sources, gm), direct, atol=3e-18, rtol=1e-5)


def test_relative_orbit_integration_agrees_with_independent_absolute_reference():
    # A compact two-body problem makes the tidal effect resolvable without astronomical subtraction.
    gm = np.array([4e8])
    radius = 1e6
    omega = np.sqrt(gm[0]/radius**3)
    def target(t): return np.array([radius*np.cos(omega*t), radius*np.sin(omega*t), 0.])
    def rk4(y, t, h, rhs):
        k1=rhs(t,y);k2=rhs(t+h/2,y+h*k1/2);k3=rhs(t+h/2,y+h*k2/2);k4=rhs(t+h,y+h*k3)
        return y+h*(k1+2*k2+2*k3+k4)/6
    r0=np.array([35., 0., 0.]);v0=np.array([0., .1, 0.])
    local=np.r_[r0,v0];absolute=np.r_[target(0)+r0,v0+[0,omega*radius,0]]
    def local_rhs(t,y): return np.r_[y[3:],differential_gravity(y[:3],[-target(t)],gm)]
    def absolute_rhs(t,y): return np.r_[y[3:],-gm[0]*y[:3]/np.linalg.norm(y[:3])**3]
    for step in range(1000):
        local=rk4(local,step*.1,.1,local_rhs);absolute=rk4(absolute,step*.1,.1,absolute_rhs)
    np.testing.assert_allclose(local[:3],absolute[:3]-target(100),atol=1e-7,rtol=0)


def test_orbits_only_solar_and_old_bc_contract_remains_unchanged():
    raw=defaults();assert raw["solar_dynamics"] is False
    raw["solar_dynamics"]=True
    with pytest.raises(ValueError,match="only in the Solar"):
        validate_config(raw)
    raw["group1_scene_mode"]="solar"
    assert validate_config(raw)["solar_dynamics"]
    base=FreeFlyerConfig()
    assert "external_dynamics" not in mission_contract(base)
    altered=replace(base,external_dynamics={"model":"test","epoch":100})
    assert mission_contract(altered)["external_dynamics"]["epoch"] == 100


def test_bc_search_preserves_solar_choice_and_checkpoint_loads_it(tmp_path):
    import torch
    from types import SimpleNamespace
    from interface.learning_requests import validate_learning_settings
    from autonomous.behavior_cloning.p1_automl_search import optimization_settings
    from autonomous.behavior_cloning import bc_model
    from interface.isaac.isaac_policy import isaac_bc
    with pytest.raises(ValueError, match="GPU batch flights"):
        validate_learning_settings({"scene": "solar", "solar_dynamics": True})
    # Historical process settings and ordinary checkpoint playback retain their Solar contract.
    choices = validate_learning_settings({"scene": "solar", "solar_dynamics": True,
                                          "flight_backend": "process"})
    assert optimization_settings(choices)["base_config"]["solar_dynamics"]
    mission = replace(FreeFlyerConfig(), external_dynamics={"model": "test", "epoch": 100})
    contract = mission_contract(mission)
    payload = {"schema": bc_model.CHECKPOINT_SCHEMA, "feature_schema": bc_model.FEATURE_SCHEMA,
        "frame_size": bc_model.FRAME_SIZE, "history_steps": 1, "hidden_sizes": [32],
        "mission_contract": contract, "contract_hash": bc_model.contract_hash(contract),
        "state_dict": bc_model.BCNetwork(bc_model.FRAME_SIZE, (32,)).state_dict()}
    path = tmp_path / "solar.pt"
    torch.save(payload, path)
    assert bc_model.read_checkpoint(path)["mission_contract"] == contract
    args = SimpleNamespace(checkpoint=str(path), resolved_run_config={"solar_dynamics": False})
    with pytest.raises(ValueError, match="orbital dynamics differs"):
        isaac_bc.configure_mission(FreeFlyerConfig(), args)
