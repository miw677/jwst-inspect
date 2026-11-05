"""Display qualified orbital and inspector diagnostics without owning physical state."""

import copy
import math

from .common import knob


def inspector_diagnostics(packet, world_et, world_branch):
    if packet is None:
        return {"available": False, "reason": "No accepted VERITAS encounter packet is active."}
    if not math.isfinite(float(packet["et"])) or packet["et"] != world_et or packet["environment_branch"] != world_branch:
        return {
            "available": False,
            "reason": "Inspector diagnostics do not match the accepted world epoch and branch.",
            "packet_epoch": packet["et"],
            "world_epoch": world_et,
            "packet_world_branch": packet["environment_branch"],
            "world_branch": world_branch,
        }
    return {
        "schema": "observatory-inspector-diagnostics-v1",
        "available": True,
        "owner": packet["solver_owner"],
        "epoch_tdb_s": packet["et"],
        "world_branch": world_branch,
        "inspector_branch": packet["branch"],
        "step_id": packet["step_id"],
        "evaluation": {
            "resources_and_safety": "accepted endpoint state",
            "actuator_actual_terms": "last integration substep; substep evaluation time is not separately recorded",
            "commands_and_allocation": "latest control update; command evaluation time is not separately recorded",
        },
        "absolute_total_force_available": False,
        "physx_statistics": False,
        "access": "privileged simulation truth; not detector observations",
        "packet": copy.deepcopy(packet),
        "limitations": [
            "Partial local-solver diagnostics are not a complete absolute force or acceleration budget.",
            "Conservative clearance and center-in-frame flags are not detailed mesh/contact or sensor calibration acceptance.",
        ],
    }


def inspector_sections(diagnostics):
    if not diagnostics.get("available"):
        return [("VERITAS availability", diagnostics.get("reason", "Inspector diagnostics unavailable."))]
    packet = diagnostics["packet"]
    actuators = packet.get("actuators", {})
    resources = packet.get("resources", {})
    safety = packet.get("safety", {})

    def value(mapping, key, unit=""):
        if key not in mapping:
            return "not reported"
        item = mapping[key]
        if isinstance(item, list):
            result = "(" + ", ".join(f"{x:.7g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x) for x in item) + ")"
        elif isinstance(item, (float, int)) and not isinstance(item, bool):
            result = f"{item:.8g}"
        else:
            result = str(item)
        return f"{result} {unit}".strip()

    force_rows = [
        f"Actual RCS force, body: {value(actuators, 'actual_force_body_n', 'N')}",
        f"Actual RCS torque about COM, body: {value(actuators, 'actual_torque_body_nm', 'N m')}",
        f"Commanded force, body: {value(actuators, 'commanded_force_body_n', 'N')}",
        f"Commanded torque, body: {value(actuators, 'commanded_torque_body_nm', 'N m')}",
        f"Mass-flux transport force, body: {value(actuators, 'mass_flux_force_body_n', 'N')}",
        f"Mass-flux transport torque, body: {value(actuators, 'mass_flux_torque_body_nm', 'N m')}",
        f"SRP acceleration, ECLIPJ2000: {value(actuators, 'srp_acceleration_m_s2', 'm/s²')}",
        f"Earth nonspherical acceleration, ECLIPJ2000: {value(actuators, 'earth_nonspherical_acceleration_m_s2', 'm/s²')}",
        f"SRP torque, body: {value(actuators, 'srp_torque_body_nm', 'N m')}",
    ]
    residual = actuators.get("allocation_residual")
    if residual is not None:
        if len(residual) != 6:
            raise ValueError("inspector allocation residual must contain force and torque components")
        force_rows.extend(
            [
                f"Allocation force residual, body: {value({'v': residual[:3]}, 'v', 'N')}",
                f"Allocation torque residual, body: {value({'v': residual[3:]}, 'v', 'N m')}",
            ]
        )
    return [
        (
            "VERITAS owner and evaluation",
            f"Accepted ET {diagnostics['epoch_tdb_s']:.9f} TDB s | inspector step {diagnostics['step_id']}\n{diagnostics['owner']}\nWorld branch: {diagnostics['world_branch']}\nInspector branch: {diagnostics['inspector_branch']}\nPhase {packet['phase']} | status {packet['status']} | reason {packet.get('reason')}\n"
            + "\n".join(f"{name.replace('_', ' ')}: {text}" for name, text in diagnostics["evaluation"].items()),
        ),
        ("VERITAS force and torque terms", "\n".join(force_rows)),
        (
            "VERITAS actuators",
            f"Thruster interval on-fractions: {value(actuators, 'thruster_fraction')}\nPlume-enabled mask: {value(actuators, 'plume_enabled')}\nPlume-blocked thrusters at allocation: {value(actuators, 'plume_blocked_thrusters')}\nTracking error: {value(actuators, 'tracking_error_m', 'm')}\nManeuver attitude: {value(actuators, 'maneuver_attitude')}",
        ),
        (
            "VERITAS resources",
            f"Mass: {value(resources, 'mass_kg', 'kg')} | propellant: {value(resources, 'propellant_kg', 'kg')}\nBattery: {value(resources, 'battery_energy_j', 'J')} | fraction: {value(resources, 'battery_fraction')}\nSolar input: {value(actuators, 'solar_power_w', 'W')} | load: {value(actuators, 'load_power_w', 'W')}\nIlluminated solar fraction: {value(actuators, 'illuminated_solar_fraction')}\nFuel consumed in last substep: {value(actuators, 'fuel_consumed_kg', 'kg')}",
        ),
        (
            "VERITAS safety",
            f"Conservative surface clearance: {value(safety, 'surface_clearance_bound_m', 'm')}\nRequired clearance with stopping and uncertainty margin: {value(safety, 'minimum_required_m', 'm')}\nStopping margin: {value(safety, 'stopping_margin_m', 'm')}\nRelative speed: {value(safety, 'relative_speed_m_s', 'm/s')} | closing speed: {value(safety, 'closing_speed_m_s', 'm/s')}\nCamera Sun-safe: {value(safety, 'camera_sun_safe')} | target center in field: {value(safety, 'camera_target_center_in_frame')}\nCamera geometry valid: {value(safety, 'camera_valid')} | solar elongation: {value(safety, 'camera_solar_elongation_deg', 'deg')}\n{value(safety, 'geometry')}",
        ),
        (
            "VERITAS qualification",
            str(packet.get("qualification", "Not provided"))
            + "\n"
            + diagnostics["access"]
            + "\n"
            + "\n".join(diagnostics["limitations"])
            + "\nNo PhysX statistics or invented absolute total force are reported.",
        ),
    ]


class ForcePanel:
    def __init__(self):
        import omni.ui as ui

        self.window = ui.Window("Orbital Forces", width=knob("OBS_FORCE_PANEL_WIDTH", 760), height=knob("OBS_FORCE_PANEL_HEIGHT", 800))
        self.signature = None
        self.budget = None

    def update(self, budget):
        import omni.ui as ui

        if self.budget is budget:
            return
        bodies = budget.get("bodies", {})
        body_signature = tuple((name, tuple(body["components"])) for name, body in bodies.items())
        inspector = inspector_sections(budget["inspector"]) if "inspector" in budget else []
        signature = (body_signature, tuple(title for title, text in inspector))
        if signature != self.signature:
            self.signature = signature
            self.labels = {}
            self.inspector_labels = {}
            self.window.frame.clear()
            with self.window.frame:
                with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                    with ui.VStack(spacing=knob("OBS_FORCE_PANEL_SPACING", 5)):
                        self.header = ui.Label("", height=knob("OBS_FORCE_PANEL_HEADER_HEIGHT", 130), word_wrap=True)
                        for title, text in inspector:
                            ui.Label(title, height=knob("OBS_FORCE_PANEL_TITLE_HEIGHT", 28))
                            self.inspector_labels[title] = ui.Label("", height=0, word_wrap=True)
                        for name, keys in body_signature:
                            ui.Label(name, height=knob("OBS_FORCE_PANEL_TITLE_HEIGHT", 28))
                            self.labels[name] = {}
                            for key in ("total", *keys, "radiation"):
                                self.labels[name][key] = ui.Label("", height=knob("OBS_FORCE_PANEL_ROW_HEIGHT", 48), word_wrap=True)
                        self.footer = ui.Label("", height=knob("OBS_FORCE_PANEL_FOOTER_HEIGHT", 150), word_wrap=True)
        self.budget = budget
        if budget.get("epoch"):
            self.header.text = f"{budget['epoch']['utc']} UTC\n{budget['epoch']['tdb']} TDB\n{budget['evaluation']}\n{budget['owner']}\nFrame: {budget['frame']}\nBranch: {budget['branch']}"
        else:
            self.header.text = budget.get("reason", "Orbital force budget unavailable; accepted inspector diagnostics appear separately below.")
        for title, text in inspector:
            self.inspector_labels[title].text = text
        for name, body in bodies.items():
            self.labels[name][
                "total"
            ].text = f"Total acceleration: {body['total_magnitude_m_s2']:.9g} m/s²\nAccounting residual: {body['accounting_residual_m_s2']:.6g} m/s²"
            for key, term in body["components"].items():
                vector = ", ".join(f"{value:.7g}" for value in term["acceleration_m_s2"])
                self.labels[name][key].text = f"{key.replace('_', ' ')}: {term['magnitude_m_s2']:.9g} m/s²\n(x, y, z) = ({vector}) m/s²"
            self.labels[name][
                "radiation"
            ].text = f"Incident solar pressure: {body['incident_pressure_n_m2']} N/m²\nIlluminated solar fraction: {body['illuminated_solar_fraction']}; effective Cr A/m: {body['effective_cr_area_over_mass_m2_kg']} m²/kg"
        self.footer.text = "Model qualifications:\n" + "\n".join(budget.get("limitations", []))
