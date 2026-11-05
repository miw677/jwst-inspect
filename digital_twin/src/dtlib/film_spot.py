"""Hot spot on a sunshield layer under sunlight a perforation admits through the layer above.

The admitted beam is traced exactly between the two parallel films (specular coatings, the solar disc, every bounce
until the weight left is below a cutoff), and the absorbed power drives the steady in-plane conduction and radiation of
the coated film, solved on an axisymmetric grid on the GPU. A closed-form disc solution checks the solver in its linear
limit. Every number comes from the caller's sourced inputs or a documented knob.
"""

import os

import cupy as cp  # rays and the radial solve on the device
import cupyx.scipy.sparse as css  # tridiagonal system
import cupyx.scipy.sparse.linalg as cssl  # sparse direct solve
import numpy as np  # host scalars
from cupyx.scipy import special as csp  # modified Bessel functions for the disc solution

from dtlib.thermal_mc import SIGMA

RRR_HIGH_K = 300.0  # the warm temperature of the residual resistance ratio R(300 K)/R(4 K) as Tuttle et al. define it


def spot_knobs(run_mode):
    """Knobs of the hot-spot trace and solve, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"rays": int(float(os.environ.get("DT_SPOT_RAYS", "1.6e7" if full else "1e6"))),  # admitted rays per trace
            "batch_rays": int(float(os.environ.get("DT_SPOT_BATCH_RAYS", "4e6"))),  # rays traced at once, bounding device memory
            "max_bounces": int(os.environ.get("DT_SPOT_MAX_BOUNCES", "200")),  # round trips between the films before the remaining weight is reported unresolved
            "weight_cutoff": float(os.environ.get("DT_SPOT_WEIGHT_CUTOFF", "1e-12")),  # stop when the weight still travelling falls below this fraction of the admitted power
            "dr_frac": float(os.environ.get("DT_SPOT_DR_FRAC", "0.05" if full else "0.2")),  # radial cell over the hole radius inside the fine zone
            "fine_radii": float(os.environ.get("DT_SPOT_FINE_RADII", "8")),  # uniform cells out to this many hole radii, past the footprint and its penumbra
            "growth": float(os.environ.get("DT_SPOT_GROWTH", "1.02" if full else "1.05")),  # ratio of successive cell widths beyond the fine zone
            "domain_lengths": float(os.environ.get("DT_SPOT_DOMAIN_LENGTHS", "12")),  # grid radius in healing lengths sqrt(K/h) of the film
            "tol_k": float(os.environ.get("DT_SPOT_TOL_K", "1e-10")),  # Newton step that ends the solve
            "max_iter": int(os.environ.get("DT_SPOT_MAX_ITER", "100")),
            "seed": int(os.environ.get("DT_SEED", "50"))}


def projectile_diameter(energy_j, speed_ms, density_kgm3):
    """Diameter of a sphere of the given density carrying the given kinetic energy at the given speed."""
    return (12.0 * energy_j / (np.pi * density_kgm3 * speed_ms**2)) ** (1.0 / 3.0)


def effective_emittance(e1, e2):
    """Two-parallel-surface effective emittance."""
    return 1.0 / (1.0 / e1 + 1.0 / e2 - 1.0)


def sheet_conductance(temp_k, r_warm_ohm, rrr, lorenz, sides, kapton_k, kapton_m, xp=np):
    """In-plane conductance of one square of film, W/K: Wiedemann-Franz on each aluminium side plus the polyimide.

    Each side's sheet resistance follows Matthiessen's rule, the residual R(300 K)/RRR plus a phonon term linear in
    temperature through R(300 K); for aluminium that linear term overstates the resistance below room temperature, so
    the conductance is understated and the spot is overstated, never the reverse.
    """
    t = xp.asarray(temp_k, dtype=xp.float64)
    r_res = r_warm_ohm / rrr
    r_t = r_res + (r_warm_ohm - r_res) * t / RRR_HIGH_K
    return sides * lorenz * t / r_t + kapton_k * kapton_m


def radial_grid(hole_r, r_max, knobs):
    """Cell edges from the axis: uniform over the fine zone, then geometrically growing cells to at least r_max."""
    dr = knobs["dr_frac"] * hole_r
    fine = np.arange(0.0, knobs["fine_radii"] * hole_r + 0.5 * dr, dr)
    edges = [fine]
    width, r = dr, fine[-1]
    out = []
    while r < r_max:
        width *= knobs["growth"]
        r += width
        out.append(r)
    edges.append(np.asarray(out))
    return np.concatenate(edges)


def trace_admitted(hole_r, gap_m, sun_half_angle, alpha_lower, alpha_upper, r_edges, knobs):
    """Specular trace of sunlight entering a hole in the upper film along its normal; power fractions absorbed per radial bin on both films, escaped back out of the hole, outside the grid and unresolved."""
    edges = cp.asarray(r_edges, dtype=cp.float64)
    nb = len(r_edges) - 1
    lower, upper = cp.zeros(nb), cp.zeros(nb)
    escaped = outside = unresolved = 0.0
    bounces_used = 0
    rng = cp.random.default_rng(knobs["seed"])
    n_total = knobs["rays"]
    cos_max = float(np.cos(sun_half_angle))
    for start in range(0, n_total, knobs["batch_rays"]):
        n = min(knobs["batch_rays"], n_total - start)
        # entry points uniform over the hole; directions uniform in solid angle over the solar disc about the normal
        rho = hole_r * cp.sqrt(rng.random(n))
        phi = 2 * cp.pi * rng.random(n)
        x, y = rho * cp.cos(phi), rho * cp.sin(phi)
        cos_t = 1.0 - rng.random(n) * (1.0 - cos_max)
        tan_t = cp.sqrt(1.0 - cos_t**2) / cos_t
        psi = 2 * cp.pi * rng.random(n)
        step_x, step_y = gap_m * tan_t * cp.cos(psi), gap_m * tan_t * cp.sin(psi)
        w = cp.full(n, 1.0 / n_total)
        for bounce in range(knobs["max_bounces"]):
            # down to the lower film: absorb, reflect the rest specularly
            x += step_x
            y += step_y
            r = cp.hypot(x, y)
            dep = w * alpha_lower
            lower += cp.histogram(r, bins=edges, weights=dep)[0]
            outside += float(dep[r >= edges[-1]].sum())
            w = w * (1.0 - alpha_lower)
            # up to the upper film: leave through the hole, or absorb and reflect
            x += step_x
            y += step_y
            r = cp.hypot(x, y)
            out = r < hole_r
            escaped += float(w[out].sum())
            w = cp.where(out, 0.0, w)
            dep = w * alpha_upper
            upper += cp.histogram(r, bins=edges, weights=dep)[0]
            outside += float(dep[r >= edges[-1]].sum())
            w = w * (1.0 - alpha_upper)
            bounces_used = max(bounces_used, bounce + 1)
            if float(w.sum()) < knobs["weight_cutoff"] * n / n_total:
                break
        unresolved += float(w.sum())
    lower_f, upper_f = float(lower.sum()), float(upper.sum())
    closure = 1.0 - (lower_f + upper_f + escaped + outside + unresolved)
    return lower, upper, {"lower": lower_f, "upper": upper_f, "escaped": escaped, "outside": outside, "unresolved": unresolved, "closure": closure, "round_trips": bounces_used}


def disc_overlap(r_edges, radius):
    """Area of each annulus of the grid inside a centred disc."""
    e = cp.minimum(cp.asarray(r_edges, dtype=cp.float64), radius)
    return cp.pi * (e[1:] ** 2 - e[:-1] ** 2)


def solve_spot(r_edges, q_cell_w, conductance, eps_total, t_inf, knobs, linear=None):
    """Steady temperature of an axisymmetric film with absorbed power per annulus, in-plane conduction and the radiation of its excess emission, held at t_inf at the grid edge.

    With linear=(K, h) the conductance is K per square and the excess loss h (T - t_inf) per area, the closed-form
    disc solution's assumptions; otherwise the conductance is the callable at the face temperatures and the loss is
    sigma eps_total (T^4 - t_inf^4), which takes the healthy balance of the film as the background the spot sits on.
    """
    r = cp.asarray(r_edges, dtype=cp.float64)
    rc = 0.5 * (r[1:] + r[:-1])
    area = cp.pi * (r[1:] ** 2 - r[:-1] ** 2)
    q = cp.asarray(q_cell_w, dtype=cp.float64)
    n = len(rc)
    t = cp.full(n, float(t_inf))

    def pieces(t):
        if linear is None:
            kf, kb = conductance(0.5 * (t[1:] + t[:-1])), conductance(0.5 * (t[-1:] + t_inf))
            rad, drad = area * SIGMA * eps_total * (t**4 - t_inf**4), area * 4 * SIGMA * eps_total * t**3
        else:
            kf, kb = cp.full(n - 1, linear[0]), cp.full(1, linear[0])
            rad, drad = area * linear[1] * (t - t_inf), area * linear[1]
        g = 2 * cp.pi * r[1:-1] * kf / (rc[1:] - rc[:-1])
        gb = 2 * cp.pi * r[-1] * kb[0] / (r[-1] - rc[-1])
        f = q - rad
        f[:-1] += g * (t[1:] - t[:-1])
        f[1:] += g * (t[:-1] - t[1:])
        f[-1] += gb * (t_inf - t[-1])
        return f, g, gb, rad, drad

    step, iterations = float("inf"), 0
    while iterations < knobs["max_iter"]:
        iterations += 1
        f, g, gb, rad, drad = pieces(t)
        diag = -drad.copy()
        diag[:-1] -= g
        diag[1:] -= g
        diag[-1] -= gb
        jac = css.diags([g, diag, g], [-1, 0, 1], format="csr")
        dt = cssl.spsolve(jac, -f)
        t = t + dt
        step = float(cp.abs(dt).max())
        if step < knobs["tol_k"]:
            break
    f, g, gb, rad, _ = pieces(t)
    absorbed, radiated, boundary = float(q.sum()), float(rad.sum()), float(gb * (t[-1] - t_inf))
    return t, {"iterations": iterations, "last_step_k": step, "absorbed_w": absorbed, "radiated_w": radiated, "boundary_w": boundary,
               "closure": (absorbed - radiated - boundary) / absorbed, "boundary_frac": boundary / absorbed, "residual_w": float(cp.abs(f).max()), "peak_rise_k": float(t[0] - t_inf)}


def disc_rise(r, radius, flux, sheet_k, h):
    """Closed-form linear rise of an infinite film, conductance sheet_k per square and loss h per area, under uniform absorbed flux inside a disc."""
    big_l = float(np.sqrt(sheet_k / h))
    x, xa = cp.asarray(r, dtype=cp.float64) / big_l, radius / big_l
    inside = flux / h * (1.0 - xa * csp.k1(cp.asarray(xa)) * csp.i0(x))
    outside = flux / h * xa * csp.i1(cp.asarray(xa)) * csp.k0(x)
    return cp.where(x < xa, inside, outside)
