"""Pinned SPICE reference states, physical body orientation and spacecraft provenance."""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path

import numpy as np
import spiceypy as spice
from scipy.interpolate import CubicHermiteSpline

from .common import kernel_directory
from .layout import package_root

SPICE_LOCK = threading.RLock()


class Reference:
    def __init__(self, root, config):
        self.root, self.config = Path(root), config
        self.bodies = config["bodies"]
        self.names = [b["name"] for b in self.bodies]
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.mu = np.zeros(len(self.names))
        self.body_mu = np.zeros(len(self.names))
        self.kernel_paths = [kernel_directory(self.root, config) / url.rsplit("/", 1)[-1] for url in config["kernel_urls"]]
        self.radii = np.zeros((len(self.names), 3))
        self.crafts = {}
        with SPICE_LOCK:
            for path in self.kernel_paths:
                spice.furnsh(str(path))
            for i, b in enumerate(self.bodies):
                if "spice_id" in b:
                    self.mu[i] = spice.bodvrd(str(b.get("gravity_id", b["spice_id"])), "GM", 1)[1][0] * 1e9
                    self.body_mu[i] = spice.bodvrd(str(b["spice_id"]), "GM", 1)[1][0] * 1e9
                    self.radii[i] = spice.bodvrd(str(b["radii_id"]), "RADII", 3)[1] * 1e3
                else:
                    self._load_craft(b, i)

    def _load_craft(self, b, i):
        with (self.root / "inputs/predecessor" / b["state_file"]).open() as stream:
            rows = list(csv.DictReader(stream))
        et = np.array([(float(row["jd_tdb"]) - 2451545.0) * 86400 for row in rows])
        p = np.array([[float(row[f"sc_sun_{a}_km"]) * 1e3 for a in "xyz"] for row in rows])
        v = np.array([[float(row[f"v_sun_{a}_km_s"]) * 1e3 for a in "xyz"] for row in rows])
        if np.any(np.diff(et) <= 0) or not np.isfinite(p).all() or not np.isfinite(v).all():
            raise ValueError(f"invalid or duplicate spacecraft samples: {b['name']}")
        self.crafts[b["name"]] = {"et": et, "position": p, "velocity": v, "spline": CubicHermiteSpline(et, p, v, extrapolate=False)}
        mission = json.loads((package_root() / "config/observatory/mission_sources.json").read_text())
        refinements = []
        for query in mission["reference_queries"]:
            if query["body"] != b["name"]:
                continue
            path = self.root / "inputs/horizons" / (query["name"] + ".csv")
            if not path.is_file():
                continue
            records = np.loadtxt(path, delimiter=",", skiprows=1)
            times = (records[:, 0] - 2451545.0) * 86400
            positions = records[:, 1:4] * 1e3
            velocities = records[:, 4:7] * 1e3
            refinements.append(
                {
                    "et": times,
                    "position": positions,
                    "velocity": velocities,
                    "source": str(path),
                    "kind": query["kind"],
                    "cadence_s": float(np.median(np.diff(times))),
                }
            )
        for data in sorted(refinements, key=lambda d: d["cadence_s"], reverse=True):
            keep = (et < data["et"][0]) | (et > data["et"][-1])
            et = np.r_[et[keep], data["et"]]
            p = np.vstack((p[keep], data["position"]))
            v = np.vstack((v[keep], data["velocity"]))
            order = np.argsort(et)
            et, p, v = et[order], p[order], v[order]
        if refinements:
            if np.any(np.diff(et) <= 0):
                raise ValueError(f"duplicate merged mission times for {b['name']}")
            self.crafts[b["name"]].update(
                et=et,
                position=p,
                velocity=v,
                spline=CubicHermiteSpline(et, p, v, extrapolate=False),
                refinements=[{k: v for k, v in d.items() if k not in ("et", "position", "velocity")} for d in refinements],
            )
        sidecar = json.loads((self.root / "inputs/predecessor" / b["sidecar"]).read_text())
        self.crafts[b["name"]]["attitude"] = sidecar["attitude"]
        self.radii[i] = np.linalg.norm(np.asarray(sidecar["alignment"]["size_m"])) / 2

    def epoch(self, text):
        with SPICE_LOCK:
            return float(spice.str2et(text))

    def clock(self, et):
        with SPICE_LOCK:
            return {"utc": spice.et2utc(et, "ISOC", 3), "tdb": spice.timout(et, "YYYY-MM-DD HR:MN:SC.### ::TDB"), "jd_tdb": 2451545.0 + et / 86400}

    def states(self, et):
        states = np.zeros((len(self.names), 6))
        active = np.ones(len(self.names), dtype=bool)
        with SPICE_LOCK:
            for i, b in enumerate(self.bodies):
                if "spice_id" in b:
                    states[i] = np.asarray(spice.spkezr(str(b["spice_id"]), et, "ECLIPJ2000", "NONE", "0")[0]) * 1e3
            sun = states[self.indices["Sun"]]
            for name, data in self.crafts.items():
                i = self.indices[name]
                if data["et"][0] <= et <= data["et"][-1]:
                    states[i] = np.r_[data["spline"](et), data["spline"](et, 1)] + sun
                else:
                    active[i] = False
        return states, active

    def gravity_centers(self, et, states):
        centers = np.asarray(states)[:, :3].copy()
        with SPICE_LOCK:
            for i, body in enumerate(self.bodies):
                if "spice_id" in body and body.get("gravity_id", body["spice_id"]) != body["spice_id"]:
                    offset = spice.spkezr(str(body["gravity_id"]), et, "ECLIPJ2000", "NONE", str(body["spice_id"]))[0]
                    centers[i] += np.asarray(offset[:3]) * 1e3
        return centers

    def orientations(self, et, states=None):
        result = {}
        with SPICE_LOCK:
            for b in self.bodies:
                if "frame" in b:
                    result[b["name"]] = np.asarray(spice.pxform(b["frame"], "ECLIPJ2000", et))
        if states is None:
            states, active = self.states(et)
        else:
            active = np.linalg.norm(states[:, :3], axis=1) > 0
        for name, data in self.crafts.items():
            i = self.indices[name]
            if not active[i]:
                continue
            a = data["attitude"]
            ra, dec = np.radians([a["target_ra_deg"], a["target_dec_deg"]])
            z = self.sky_rotation() @ np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
            sun = states[self.indices["Sun"], :3] - states[i, :3]
            sun /= np.linalg.norm(sun)
            x = sun - np.dot(sun, z) * z
            if np.linalg.norm(x) < np.finfo(float).eps:
                raise ValueError(f"undefined sunward attitude axis for {name}")
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            angle = np.degrees(np.arccos(np.clip(np.dot(sun, z), -1, 1)))
            if not a["elongation_window_deg"][0] <= angle <= a["elongation_window_deg"][1]:
                raise ValueError(f"{name} target violates solar elongation: {angle}")
            roll = np.radians(a["roll_deg"])
            c, s = np.cos(roll), np.sin(roll)
            result[name] = np.column_stack((c * x + s * y, -s * x + c * y, z))
        return result

    def sky_rotation(self):
        with SPICE_LOCK:
            return np.asarray(spice.pxform("J2000", "ECLIPJ2000", 0))

    def body_orientation(self, name, et):
        frame = self.bodies[self.indices[name]]["frame"]
        with SPICE_LOCK:
            return np.asarray(spice.pxform(frame, "ECLIPJ2000", et))

    def kernel_coverage(self):
        """The ephemeris window every loaded SPK covers for every planetary body at once, read from the kernels' own coverage windows."""
        if getattr(self, "_kernel_coverage", None) is not None:
            return self._kernel_coverage
        start, end = -np.inf, np.inf
        with SPICE_LOCK:
            for body in self.bodies:
                if "spice_id" not in body:
                    continue
                cell = spice.cell_double(2000)
                for path in self.kernel_paths:
                    if path.suffix.lower() in (".bsp",):
                        spice.spkcov(str(path), int(body["spice_id"]), cell)
                count = spice.wncard(cell)
                if count == 0:
                    continue
                start = max(start, min(spice.wnfetd(cell, i)[0] for i in range(count)))
                end = min(end, max(spice.wnfetd(cell, i)[1] for i in range(count)))
        if not np.isfinite(start) or not np.isfinite(end):
            raise RuntimeError("no SPK coverage window could be read from the loaded kernels")
        self._kernel_coverage = (float(start), float(end))
        return self._kernel_coverage

    def coverage(self):
        return {
            name: {"start": self.clock(data["et"][0]), "end": self.clock(data["et"][-1]), "kind": "merged reconstructed and predicted Horizons vectors"}
            for name, data in self.crafts.items()
        }
