"""Scripted form ownership, legacy parameter preservation and independent descriptions."""
from interface.dashboard.dashboard_config import defaults, describe_policies, validate_config
from interface.dashboard.dashboard_policy import dashboard_scripted
from autonomous.environment.parameter_settings import CONTROL_GRIDS, control_space
from interface.dashboard.dashboard_config import motion_profiles


def test_control_ranges_and_defaults_match_backend_validation():
    """Every generated slider maps to the same core default and bounds used by saved configuration."""
    form = dashboard_scripted.describe_controls()
    config = dashboard_scripted.default_config()
    for section in form["sections"]:
        for field in section["fields"]:
            group, name = field["path"].split(".")
            assert (field["min"], field["max"]) == dashboard_scripted.PARAMETER_RANGES[group][name]
            assert field["base"] == config[group][name]
            for value in (field["min"], field["max"]):
                assert validate_config({'scene': 'simple', group: {name: value}})[group][name] == value
    form["sections"][0]["fields"][0]["name"] = "changed"
    assert dashboard_scripted.describe_controls()["sections"][0]["fields"][0]["name"] == "Distance recovery"


def test_inactive_scripted_fields_survive_ppo_selection_and_old_configs():
    """Switching policies does not discard the user's saved gains, including original v2 speed ranges."""
    for legacy in (False, True):
        config = defaults(legacy=legacy)
        config.update(controller="ppo", checkpoint="model.pt")
        config["scripted"]["radial_gain_per_s"] = 0.65
        if legacy:
            config['scene'] = 'simple'
            config["scripted"]["orbit_speed_mps"] = 1.8
        result = validate_config(config)
        assert result["scripted"] == config["scripted"]
        result.update(controller="scripted", checkpoint="")
        assert validate_config(result)["scripted"] == config["scripted"]


def test_every_slider_id_and_config_binding_is_unique():
    """New policy forms must not overwrite another form's DOM node or configuration binding."""
    fields = [field for form in describe_policies() for section in form.get("sections", [])
              for field in section["fields"]]
    assert len({field["id"] for field in fields}) == len(fields)
    assert len({field["path"] for field in fields}) == len(fields)


def test_scripted_and_bc_share_names_bounds_steps_and_independent_torque():
    """The manual form and AutoML catalog describe the same flight controls in both scenes."""
    for scene in ('simple', 'group1'):
        config = validate_config({'scene': scene})
        search = control_space(config)
        profile = motion_profiles()[scene]
        assert profile['controls'] == search
        assert len(search) == 14 and 'safety_speed_fraction' not in search
        for section in dashboard_scripted.describe_controls()['sections']:
            for field in section['fields']:
                item = search[field['path'].split('.')[1]]
                assert (field['name'], field['min'], field['max'], field['step']) == (
                    item['label'], item['minimum'], item['maximum'], item['step'])
        config['mission'].update(max_thrust_n=1 if scene == 'simple' else 8,
                                 max_torque_nm=.05 if scene == 'simple' else 1.5)
        resolved = validate_config(config)
        assert resolved['mission']['max_torque_nm'] == config['mission']['max_torque_nm']
        assert resolved['scripted']['safety_speed_fraction'] == 1
    assert CONTROL_GRIDS['angular_velocity_limit_radps']['step'] == .01
    assert CONTROL_GRIDS['coverage_half_angle_deg']['step'] == 1
    units = {field['path']: field['unit'] for field in dashboard_scripted.describe_controls()['sections'][0]['fields']}
    assert units == {'scripted.radial_gain_per_s': 's⁻¹', 'scripted.velocity_gain_per_s': 's⁻¹',
                     'scripted.attitude_gain_per_s2': 's⁻²', 'scripted.angular_velocity_gain_per_s': 's⁻¹'}
