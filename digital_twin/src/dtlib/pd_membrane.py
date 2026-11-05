"""Bond-based peridynamic membrane on the GPU with NVIDIA Warp: a plane-stress film with a slit, loaded in equibiaxial tension, whose bonds break at the critical stretch its tear energy sets."""

import os

import numpy as np
import warp as wp


def pd_knobs(run_mode):
    """Knobs of the tear runs, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"spacings_mm": [float(v) for v in os.environ.get("DT_PD_SPACINGS_MM", "5,2.5,1.25" if full else "5").split(",")],  # lattice spacing ladder
            "horizon_m": float(os.environ.get("DT_PD_HORIZON_M", "3")),  # horizon over lattice spacing
            "width_over_a": float(os.environ.get("DT_PD_WIDTH_OVER_A", "20")),  # square sheet side over the slit half-length
            "ramp_crossings": float(os.environ.get("DT_PD_RAMP_CROSSINGS", "40")),  # strain ramp length in sheet wave crossings, slow enough to be quasi-static
            "hold_crossings": float(os.environ.get("DT_PD_HOLD_CROSSINGS", "10")),  # hold at the target strain
            "dt_frac": float(os.environ.get("DT_PD_DT_FRAC", "0.4")),  # time step over the stable bound
            "damping_crossings": float(os.environ.get("DT_PD_DAMPING_CROSSINGS", "1")),  # velocity damping time in sheet wave crossings
            "damage_onset": float(os.environ.get("DT_PD_DAMAGE_ONSET", "0.25")),  # broken-bond fraction marking a node as cracked
            "record_every": int(os.environ.get("DT_PD_RECORD_EVERY", "50"))}


def bond_constants(e_pa, thickness_m, horizon, tear_energy):
    """Continuum micromodulus and critical stretch of 2D plane-stress bond-based peridynamics (Poisson ratio one third)."""
    c = 9.0 * e_pa / (np.pi * thickness_m * horizon**3)
    s0 = np.sqrt(4.0 * np.pi * tear_energy / (9.0 * e_pa * horizon))
    return c, s0


def lattice_constants(e_pa, thickness_m, spacing, offsets, tear_energy):
    """Micromodulus and critical stretch calibrated on the lattice itself: a uniform stretch stores E eps^2 / (1 - nu) with nu = 1/3, and cutting every bond across a line costs G t per unit length; the continuum values are their limits."""
    v0 = spacing**2 * thickness_m
    lengths = spacing * np.hypot(offsets[:, 0], offsets[:, 1])
    c = 6.0 * e_pa / (v0 * lengths.sum())
    # a bond with row offset oy > 0 crosses a line between rows oy times per column, so oy / spacing times per unit length
    up = offsets[:, 1] > 0
    crossing = (offsets[up, 1] / spacing * lengths[up]).sum()
    s0 = np.sqrt(2.0 * tear_energy * thickness_m / (c * v0**2 * crossing))
    return c, s0


@wp.kernel
def _bond_forces(x: wp.array(dtype=wp.vec2), u: wp.array(dtype=wp.vec2), w: wp.array(dtype=float), nx: int, ny: int, offsets: wp.array(dtype=wp.vec2i),
                 broken: wp.array2d(dtype=wp.int32), k_bond: float, s0: float, f: wp.array(dtype=wp.vec2)):
    i = wp.tid()
    ix = i % nx
    iy = i // nx
    fi = wp.vec2(0.0, 0.0)
    for k in range(offsets.shape[0]):
        o = offsets[k]
        jx = ix + o[0]
        jy = iy + o[1]
        if jx >= 0 and jx < nx and jy >= 0 and jy < ny and broken[i, k] == 0:
            j = jy * nx + jx
            xi = x[j] - x[i]
            y = xi + u[j] - u[i]
            l0 = wp.length(xi)
            ln = wp.length(y)
            s = (ln - l0) / l0
            if s > s0:
                # the partner bond sees the same stretch and breaks in the same step
                broken[i, k] = 1
            else:
                fi = fi + k_bond * wp.min(w[i], w[j]) * s * y / ln
    f[i] = fi


@wp.kernel
def _integrate(x: wp.array(dtype=wp.vec2), u: wp.array(dtype=wp.vec2), v: wp.array(dtype=wp.vec2), f: wp.array(dtype=wp.vec2), fext: wp.array(dtype=wp.vec2), fsnag: wp.array(dtype=wp.vec2),
               w: wp.array(dtype=float), fixed: wp.array(dtype=wp.int32), mass: float, dt: float, damp: float, strain: float, load: float, snag: float):
    i = wp.tid()
    if fixed[i] != 0:
        u[i] = strain * x[i]
        v[i] = wp.vec2(0.0, 0.0)
    else:
        vi = (v[i] + dt * (f[i] + load * fext[i] + snag * fsnag[i]) / (mass * w[i])) * (1.0 - damp * dt)
        v[i] = vi
        u[i] = u[i] + dt * vi


class Sheet:
    """A square peridynamic film with a central slit along x and optional rip-stop strips of doubled thickness parallel to y, loaded through its boundary band by an imposed strain or an applied tension."""

    def __init__(self, side, spacing, horizon_m, slit_half, strips=(), loading="strain", device="cuda:0"):
        self.h, self.delta = spacing, horizon_m * spacing
        self.nx = self.ny = int(round(side / spacing))
        g = (np.arange(self.nx) + 0.5) * spacing - side / 2
        xx, yy = np.meshgrid(g, g)
        self.x0 = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        m = int(np.floor(horizon_m + 1e-9))
        self.offsets = np.array([(i, j) for i in range(-m, m + 1) for j in range(-m, m + 1) if 0 < np.hypot(i, j) <= horizon_m + 1e-9], dtype=np.int32)
        w = np.ones(len(self.x0), dtype=np.float32)
        for centre, width in strips:
            w[np.abs(self.x0[:, 0] - centre) < width / 2] = 2.0
        self.w_host = w
        edge = side / 2 - self.delta
        band = (np.abs(self.x0[:, 0]) > edge) | (np.abs(self.x0[:, 1]) > edge)
        self.loading = loading
        fixed = (band if loading == "strain" else np.zeros(len(self.x0), dtype=bool)).astype(np.int32)
        # applied tension: an edge traction of unit stress spread over the band rows as an outward force per node, sigma t h^2 / delta with t and sigma applied at run time
        normal = np.stack([np.where(np.abs(self.x0[:, 0]) > edge, np.sign(self.x0[:, 0]), 0.0), np.where(np.abs(self.x0[:, 1]) > edge, np.sign(self.x0[:, 1]), 0.0)], axis=1)
        self.fext_unit = (normal * spacing**2 / self.delta).astype(np.float32)
        # a snag: a unit opening force on each face, spread over the face rows along the central half of the slit so it opens the tear instead of plucking out a node
        snag = np.zeros_like(self.fext_unit)
        face = (np.abs(self.x0[:, 1]) < spacing) & (np.abs(self.x0[:, 0]) <= slit_half / 2)
        for sign in (1.0, -1.0):
            sel = face & (np.sign(self.x0[:, 1]) == sign)
            snag[sel, 1] = sign / max(int(sel.sum()), 1)
        self.fsnag_unit = snag
        broken = self._slit(slit_half)
        self.device = device
        self.x = wp.array(self.x0, dtype=wp.vec2, device=device)
        self.u = wp.zeros(len(self.x0), dtype=wp.vec2, device=device)
        self.v = wp.zeros(len(self.x0), dtype=wp.vec2, device=device)
        self.f = wp.zeros(len(self.x0), dtype=wp.vec2, device=device)
        self.fext = wp.array(self.fext_unit, dtype=wp.vec2, device=device)
        self.fsnag = wp.array(self.fsnag_unit, dtype=wp.vec2, device=device)
        self.w = wp.array(w, dtype=float, device=device)
        self.fixed = wp.array(fixed, dtype=wp.int32, device=device)
        self.off = wp.array(self.offsets, dtype=wp.vec2i, device=device)
        self.broken = wp.array(broken, dtype=wp.int32, device=device)
        self.initial_broken = int(broken.sum())

    def _slit(self, a):
        """Bonds crossing the slit segment y = 0, |x| <= a, start broken."""
        n, k = len(self.x0), len(self.offsets)
        idx = np.arange(n)
        ix, iy = idx % self.nx, idx // self.nx
        broken = np.zeros((n, k), dtype=np.int32)
        for kk, (oi, oj) in enumerate(self.offsets):
            jx, jy = ix + oi, iy + oj
            ok = (jx >= 0) & (jx < self.nx) & (jy >= 0) & (jy < self.ny)
            j = np.where(ok, jy * self.nx + jx, 0)
            yi, yj = self.x0[idx, 1], self.x0[j, 1]
            cross = ok & (np.sign(yi) != np.sign(yj))
            t = np.where(cross, yi / np.where(yi - yj == 0, 1, yi - yj), 0)
            xc = self.x0[idx, 0] + t * (self.x0[j, 0] - self.x0[idx, 0])
            broken[:, kk] = (cross & (np.abs(xc) <= a)).astype(np.int32)
        return broken

    def damage(self):
        """Broken-bond fraction of every node as a (ny, nx) map."""
        return (self.broken.numpy().sum(axis=1) / len(self.offsets)).reshape(self.ny, self.nx)

    def crack_half_length(self, onset):
        """Largest |x| of a cracked node within one horizon of the slit plane, from the broken-bond fraction."""
        frac = self.damage().ravel()
        sel = (frac >= onset) & (np.abs(self.x0[:, 1]) < self.delta)
        return float(np.abs(self.x0[sel, 0]).max()) if sel.any() else 0.0

    def run(self, e_pa, rho, thickness, tear_energy, strain_target, knobs, log=None, frames_every=None, snag_max_n=0.0):
        """Ramp the equibiaxial load to its target and hold, recording strain or stress and crack half-length; under applied tension the target is the stress E strain / (1 - nu); a snag force ramps from zero to its maximum over the hold; optional damage frames."""
        c, s0 = lattice_constants(e_pa, thickness, self.h, self.offsets, tear_energy)
        v0 = self.h**2 * thickness
        k_bond = c * v0 * v0
        mass = rho * v0
        # stable explicit step from the stiffest node's bond sum, as for a mass-spring lattice
        ksum = float(sum(k_bond * 2.0 / (self.h * np.hypot(*o)) for o in self.offsets)) * float(self.w_host.max())
        dt = knobs["dt_frac"] * np.sqrt(2.0 * mass / ksum)
        wave = np.sqrt(e_pa / rho)
        crossing = self.nx * self.h / wave
        n_ramp, n_hold = int(knobs["ramp_crossings"] * crossing / dt), int(knobs["hold_crossings"] * crossing / dt)
        damp = 1.0 / (knobs["damping_crossings"] * crossing)
        stress_target = e_pa * strain_target / (1 - 1 / 3)
        rows, frames = [], []
        for step in range(n_ramp + n_hold):
            ramp = min(1.0, (step + 1) / n_ramp)
            strain = strain_target * ramp if self.loading == "strain" else 0.0
            load = stress_target * ramp * thickness if self.loading == "traction" else 0.0
            snag = snag_max_n * max(0.0, (step - n_ramp) / max(n_hold, 1))
            wp.launch(_bond_forces, dim=len(self.x0), inputs=[self.x, self.u, self.w, self.nx, self.ny, self.off, self.broken, k_bond, s0, self.f], device=self.device)
            wp.launch(_integrate, dim=len(self.x0), inputs=[self.x, self.u, self.v, self.f, self.fext, self.fsnag, self.w, self.fixed, mass, dt, damp, strain, load, snag], device=self.device)
            if step % knobs["record_every"] == 0 or step == n_ramp + n_hold - 1:
                row = {"step": step, "time_s": step * dt, "strain": strain_target * ramp, "stress_pa": stress_target * ramp, "snag_n": snag, "crack_half_m": self.crack_half_length(knobs["damage_onset"])}
                rows.append(row)
                if log is not None:
                    log(row)
            if frames_every and step % frames_every == 0:
                frames.append((step * dt, stress_target * ramp, self.damage()))
        return rows, {"c": c, "s0": s0, "dt": dt, "steps": n_ramp + n_hold, "nodes": len(self.x0), "bonds_per_node": len(self.offsets), "frames": frames}
