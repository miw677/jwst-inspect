"""Steady radiative equilibrium of an as-built spacecraft surface on the GPU with NVIDIA Warp: every side of every surface patch is an adiabatic node that absorbs sunlight and infrared traced through the scene's own meshes and re-emits by its emittance, bodies held at a set point couple by reciprocity, and one sparse linear solve gives every node temperature."""

from __future__ import annotations

import os

import numpy as np
import warp as wp

from dtlib.thermal_mc import SIGMA

ROLE_SOLVED, ROLE_BOUNDARY, ROLE_OCCLUDER = 0, 1, 2
DIRECTIONS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)


def surface_knobs(run_mode):
    """Knobs of the surface solve, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"patch_m": float(os.environ.get("DT_SURFACE_PATCH_M", "0.125" if full else "1.0")),  # patch voxel edge
            "solar_rays": int(float(os.environ.get("DT_SURFACE_SOLAR_RAYS", "8e6" if full else "2e5"))),
            "ir_rays": int(float(os.environ.get("DT_SURFACE_IR_RAYS_PER_NODE", "16384" if full else "256"))),  # infrared rays per patch side
            "max_bounces": int(os.environ.get("DT_SURFACE_MAX_BOUNCES", "400")),  # bounces before a ray is unresolved
            "offset_m": float(os.environ.get("DT_SURFACE_RAY_OFFSET_M", "1e-5")),
            "beam_lead_m": float(os.environ.get("DT_SURFACE_BEAM_LEAD_M", "1.0")),
            "batch_rays": int(float(os.environ.get("DT_SURFACE_BATCH_RAYS", "3e7"))),
            "solve_tol": float(os.environ.get("DT_SURFACE_SOLVE_TOL", "1e-12")),
            "solver": os.environ.get("DT_SURFACE_SOLVER", "gmres"),  # Jacobi-preconditioned GMRES, or a row-scaled direct factorisation
            "weld_m": float(os.environ.get("DT_SURFACE_WELD_M", "1e-6")),  # vertex weld tolerance of the closed-mesh test
            "seed": int(os.environ.get("DT_SEED", "50"))}


def closed_owner(tris: np.ndarray, owner: np.ndarray, weld_m: float) -> dict[str, int]:
    """Each owner's outward side: +1 when its triangles close a solid whose winding normals point out, -1 when they close one whose normals point in, 0 for an open surface."""
    out = {}
    for name in np.unique(owner):
        block = tris[owner == name]
        t = block.reshape(-1, 3)
        _, vid = np.unique(np.round(t / weld_m).astype(np.int64), axis=0, return_inverse=True)
        f = vid.reshape(-1, 3)
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        if not (counts.size and np.all(counts == 2)):
            out[str(name)] = 0
            continue
        centre = t.mean(axis=0)
        volume = float(np.einsum("ij,ij->i", block[:, 0] - centre, np.cross(block[:, 1] - centre, block[:, 2] - centre)).sum() / 6.0)
        out[str(name)] = 1 if volume > 0 else -1
    return out


@wp.func
def _side(face: int, d: wp.vec3, tri_n: wp.array(dtype=wp.vec3)):
    # 0 when the ray meets the side the winding normal points to, 1 for the other side
    if wp.dot(d, tri_n[face]) < 0.0:
        return 0
    return 1


@wp.kernel
def _trace(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), tri_n: wp.array(dtype=wp.vec3), absorb_front: wp.array(dtype=float),
           absorb_back: wp.array(dtype=float), node_front: wp.array(dtype=wp.int32), node_back: wp.array(dtype=wp.int32), n_cols: int, max_bounces: int, offset: float,
           seed: int, stream: int, out_bin: wp.array(dtype=wp.int32)):
    # each ray records the column that absorbs it: a patch side, a boundary or occluder bin, escaped (n_cols - 2) or unresolved (n_cols - 1)
    tid = wp.tid()
    state = wp.rand_init(seed, stream + tid)
    o = origins[tid]
    d = dirs[tid]
    for _bounce in range(max_bounces):
        q = wp.mesh_query_ray(mesh, o, d, 1.0e6)
        if not q.result:
            out_bin[tid] = n_cols - 2
            return
        f = q.face
        s = _side(f, d, tri_n)
        p = absorb_front[f]
        col = node_front[f]
        if s == 1:
            p = absorb_back[f]
            col = node_back[f]
        x = wp.mesh_eval_position(mesh, f, q.u, q.v)
        if wp.randf(state) < p:
            out_bin[tid] = col
            return
        nf = -wp.sign(wp.dot(d, tri_n[f])) * tri_n[f]
        d = d - 2.0 * wp.dot(d, nf) * nf
        o = x + offset * nf
    out_bin[tid] = n_cols - 1


class SurfaceNetwork:
    """Patches of the solved triangles, set-point bodies and occluders as Warp meshes; a patch side is a node, an occluder only casts solar shadow."""

    def __init__(self, tris, role, body, alpha_front, alpha_back, eps_front, eps_back, patch_m, n_bodies, device="cuda:0", boundary_reflects=None, untraced=None):
        self.device, self.n_bodies = device, int(n_bodies)
        self.tris = np.asarray(tris, dtype=np.float64)
        self.role, self.body = np.asarray(role), np.asarray(body)
        # a set-point triangle normally absorbs all sunlight reaching it (the CP3 convention); one marked here absorbs at its own absorptance and reflects the rest
        self.boundary_reflects = np.zeros(len(self.tris), dtype=bool) if boundary_reflects is None else np.asarray(boundary_reflects, dtype=bool) & (self.role == ROLE_BOUNDARY)
        # a set-point triangle marked untraced keeps its temperature but is left out of both ray meshes, as a coincident copy of a traced surface must be
        self.untraced = np.zeros(len(self.tris), dtype=bool) if untraced is None else np.asarray(untraced, dtype=bool) & (self.role == ROLE_BOUNDARY)
        a, b, c = self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]
        cross = np.cross(b - a, c - a)
        self.area = 0.5 * np.linalg.norm(cross, axis=1)
        self.normal = cross / np.maximum(2 * self.area, 1e-30)[:, None]
        self.centre = (a + b + c) / 3
        solved = self.role == ROLE_SOLVED
        dead = solved & (((np.asarray(eps_front) == 0) & (np.asarray(alpha_front) > 0)) | ((np.asarray(eps_back) == 0) & (np.asarray(alpha_back) > 0)))
        if dead.any():
            raise ValueError(f"{int(dead.sum())} solved triangles absorb sunlight on a side of zero emittance, which has no equation")
        # a patch is one body's co-oriented triangles in one voxel of the patch edge, sharing the coating each side carries
        cell = np.floor(self.centre / patch_m).astype(np.int64)
        orient = np.argmax(self.normal @ DIRECTIONS.T, axis=1)
        coat = np.round(np.c_[alpha_front, alpha_back, eps_front, eps_back] * 1e6).astype(np.int64)
        key = np.c_[self.body, orient, cell, coat]
        self.tri_patch = np.full(len(self.tris), -1, dtype=np.int64)
        _, ids = np.unique(key[solved], axis=0, return_inverse=True)
        self.tri_patch[solved] = ids.ravel()
        self.n_patch = int(ids.max()) + 1 if solved.any() else 0
        self.patch_area = np.bincount(self.tri_patch[solved], weights=self.area[solved], minlength=self.n_patch)
        first = np.full(self.n_patch, -1, dtype=np.int64)
        first[self.tri_patch[solved][::-1]] = np.flatnonzero(solved)[::-1]
        self.patch_body = self.body[first]
        self.patch_eps = np.c_[np.asarray(eps_front)[first], np.asarray(eps_back)[first]]
        self.patch_alpha = np.c_[np.asarray(alpha_front)[first], np.asarray(alpha_back)[first]]
        self.patch_centre = np.stack([np.bincount(self.tri_patch[solved], weights=self.area[solved] * self.centre[solved, k], minlength=self.n_patch) for k in range(3)], axis=1) / self.patch_area[:, None]
        self.patch_normal = DIRECTIONS[orient[first]]
        # nodes: patch sides with a non-zero emittance; a zero-emittance side neither emits nor absorbs and has no equation
        side_live = self.patch_eps > 0
        self.node_of = np.full((self.n_patch, 2), -1, dtype=np.int64)
        self.node_of[side_live] = np.arange(int(side_live.sum()))
        self.n_node = int(side_live.sum())
        self.node_patch, self.node_side = np.nonzero(side_live)
        self.node_area = self.patch_area[self.node_patch]
        self.node_eps = self.patch_eps[self.node_patch, self.node_side]
        # columns: nodes, then one per boundary body, one occluder bin, escaped and unresolved
        self.col_boundary, self.col_occluder = self.n_node, self.n_node + self.n_bodies
        self.n_cols = self.n_node + self.n_bodies + 3
        node_front = np.full(len(self.tris), self.col_occluder, dtype=np.int64)
        node_back = node_front.copy()
        node_front[solved] = self.node_of[self.tri_patch[solved], 0]
        node_back[solved] = self.node_of[self.tri_patch[solved], 1]
        bnd = self.role == ROLE_BOUNDARY
        node_front[bnd] = node_back[bnd] = self.col_boundary + self.body[bnd]
        self.node_front, self.node_back = node_front, node_back
        self.alpha_front, self.alpha_back = np.asarray(alpha_front, dtype=np.float64), np.asarray(alpha_back, dtype=np.float64)
        self.eps_front, self.eps_back = np.asarray(eps_front, dtype=np.float64), np.asarray(eps_back, dtype=np.float64)
        # sunlight sees every triangle; infrared sees solved and boundary triangles, occluders being transparent to it (the CP3 convention)
        self.ir_index = np.flatnonzero((self.role != ROLE_OCCLUDER) & ~self.untraced)
        self.w = {}
        for name, index in (("solar", np.flatnonzero(~self.untraced)), ("ir", self.ir_index)):
            pts = self.tris[index].reshape(-1, 3)
            self.w[name] = {"index": index, "mesh": wp.Mesh(points=wp.array(pts.astype(np.float32), dtype=wp.vec3, device=device), indices=wp.array(np.arange(len(pts), dtype=np.int32), dtype=wp.int32, device=device)),
                            "tri_n": wp.array(self.normal[index].astype(np.float32), dtype=wp.vec3, device=device),
                            "node_front": wp.array(node_front[index].astype(np.int32), dtype=wp.int32, device=device), "node_back": wp.array(node_back[index].astype(np.int32), dtype=wp.int32, device=device)}

    def describe(self) -> dict:
        """Counts of the network."""
        return {"triangles": int(len(self.tris)), "solved_triangles": int((self.role == ROLE_SOLVED).sum()), "boundary_triangles": int((self.role == ROLE_BOUNDARY).sum()),
                "occluder_triangles": int((self.role == ROLE_OCCLUDER).sum()), "patches": self.n_patch, "nodes": self.n_node, "solved_area_m2": float(self.patch_area.sum())}

    def _launch(self, name, origins, dirs, absorb_front, absorb_back, knobs, seed, stream):
        m = self.w[name]
        out = wp.empty(len(origins), dtype=wp.int32, device=self.device)
        idx = m["index"]
        wp.launch(_trace, dim=len(origins), inputs=[m["mesh"].id, origins, dirs, m["tri_n"], wp.array(np.asarray(absorb_front)[idx].astype(np.float32), dtype=float, device=self.device),
                                                     wp.array(np.asarray(absorb_back)[idx].astype(np.float32), dtype=float, device=self.device), m["node_front"], m["node_back"],
                                                     self.n_cols, knobs["max_bounces"], knobs["offset_m"], seed, stream, out], device=self.device)
        return out

    def solar(self, sun_dir, irradiance, knobs):
        """Absorbed solar power of every node from a uniform beam travelling along sun_dir, with the power each boundary, the occluders, space and unresolved rays take."""
        import cupy as cp

        d = np.asarray(sun_dir, dtype=np.float64)
        d /= np.linalg.norm(d)
        u = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        pts = self.tris.reshape(-1, 3)
        pu, pv = pts @ u, pts @ v
        lo, hi = np.array([pu.min(), pv.min()]), np.array([pu.max(), pv.max()])
        n = knobs["solar_rays"]
        rng = np.random.default_rng(knobs["seed"])
        uv = lo + rng.random((n, 2)) * (hi - lo)
        far = float((pts @ d).min()) - knobs["beam_lead_m"]
        start = uv[:, :1] * u + uv[:, 1:] * v + far * d
        beam = irradiance * float(np.prod(hi - lo))
        origins = wp.array(start.astype(np.float32), dtype=wp.vec3, device=self.device)
        dirs = wp.array(np.repeat(d[None], n, axis=0).astype(np.float32), dtype=wp.vec3, device=self.device)
        # sunlight is absorbed by a side at its solar absorptance; boundaries and occluders absorb what reaches them
        own = (self.role == ROLE_SOLVED) | self.boundary_reflects
        af = np.where(own, self.alpha_front, 1.0)
        ab = np.where(own, self.alpha_back, 1.0)
        out = self._launch("solar", origins, dirs, af, ab, knobs, knobs["seed"], 0)
        counts = cp.bincount(cp.from_dlpack(out).astype(cp.int64), minlength=self.n_cols)
        power = cp.asnumpy(counts).astype(np.float64) * beam / n
        info = {"beam_w": beam, "rays": n, "nodes_w": float(power[:self.n_node].sum()), "boundaries_w": power[self.col_boundary:self.col_occluder].tolist(), "occluders_w": float(power[self.col_occluder]),
                "escaped_w": float(power[-2]), "unresolved_w": float(power[-1])}
        info["ray_closure"] = (beam - power.sum()) / beam
        return power[:self.n_node], info

    def _emission(self, rows, knobs, rng):
        """Cosine-weighted infrared rays from area-weighted points of each node's patch, on the device."""
        import cupy as cp

        solved = np.flatnonzero(self.role == ROLE_SOLVED)
        order = solved[np.argsort(self.tri_patch[solved], kind="stable")]
        owner = self.tri_patch[order]
        starts, ends = np.searchsorted(owner, np.arange(self.n_patch)), np.searchsorted(owner, np.arange(self.n_patch), side="right")
        patch, side = self.node_patch[rows], self.node_side[rows]
        n_each = knobs["ir_rays"]
        ray_row = cp.repeat(cp.asarray(rows, dtype=cp.int64), n_each)
        p = cp.repeat(cp.asarray(patch), n_each)
        s = cp.repeat(cp.asarray(side), n_each)
        area = cp.asarray(self.area[order])
        cum = cp.concatenate([cp.zeros(1), cp.cumsum(area)])
        lo, hi = cp.asarray(starts)[p], cp.asarray(ends)[p]
        target = cum[lo] + rng.random(len(p)) * (cum[hi] - cum[lo])
        pos = cp.clip(cp.searchsorted(cum, target, side="right") - 1, lo, hi - 1)
        tri = cp.asarray(order)[pos]
        corners = cp.asarray(self.tris)[tri]
        su, r2 = cp.sqrt(rng.random(len(tri))), rng.random(len(tri))
        x = (1 - su)[:, None] * corners[:, 0] + (su * (1 - r2))[:, None] * corners[:, 1] + (su * r2)[:, None] * corners[:, 2]
        ns = cp.asarray(self.normal)[tri] * cp.where(s == 0, 1.0, -1.0)[:, None]
        helper = cp.where((cp.abs(ns[:, 2]) < 0.9)[:, None], cp.asarray([[0.0, 0.0, 1.0]]), cp.asarray([[1.0, 0.0, 0.0]]))
        tang = cp.cross(ns, helper)
        tang /= cp.linalg.norm(tang, axis=1, keepdims=True)
        bit = cp.cross(ns, tang)
        phi, ct = 2 * cp.pi * rng.random(len(tri)), cp.sqrt(rng.random(len(tri)))
        st = cp.sqrt(1 - ct**2)
        dirs = (st * cp.cos(phi))[:, None] * tang + (st * cp.sin(phi))[:, None] * bit + ct[:, None] * ns
        return (x + knobs["offset_m"] * ns).astype(cp.float32), dirs.astype(cp.float32), ray_row

    def exchange(self, knobs, log=None):
        """Sparse fraction of each node's infrared rays absorbed by every node and body, with escaped and unresolved columns; boundaries emit no rays, their coupling follows by reciprocity."""
        import cupy as cp
        import cupyx.scipy.sparse as css

        n_each = knobs["ir_rays"]
        per_batch = max(1, knobs["batch_rays"] // n_each)
        rng = cp.random.default_rng(knobs["seed"] + 1)
        # infrared is absorbed at each side's emittance (Kirchhoff, grey), a boundary's sides carrying its bounded emittance, so reciprocity holds
        af, ab = self.eps_front, self.eps_back
        keys, vals, stream = [], [], 0
        for start in range(0, self.n_node, per_batch):
            rows = np.arange(start, min(self.n_node, start + per_batch))
            o, d, ray_row = self._emission(rows, knobs, rng)
            out = self._launch("ir", wp.from_dlpack(o, dtype=wp.vec3), wp.from_dlpack(d, dtype=wp.vec3), af, ab, knobs, knobs["seed"] + 2, stream)
            stream += len(o)
            u, c = cp.unique(ray_row * self.n_cols + cp.from_dlpack(out).astype(cp.int64), return_counts=True)
            keys.append(u)
            vals.append(c)
            if log:
                log(f"nodes {rows[0]}-{rows[-1]} of {self.n_node}: {len(o)} rays, {len(u)} non-zero entries")
            del o, d, ray_row, out
        key, val = cp.concatenate(keys), cp.concatenate(vals).astype(cp.float64)
        r, c = key // self.n_cols, key % self.n_cols
        frac = css.csr_matrix((val / n_each, (r, c)), shape=(self.n_node, self.n_cols))
        row_sum = cp.asarray(frac.sum(axis=1)).ravel()
        info = {"escaped_frac": float(frac[:, self.n_cols - 2].toarray().mean()), "unresolved_frac_max": float(frac[:, self.n_cols - 1].toarray().max()),
                "ray_closure": float(cp.abs(row_sum - 1.0).max()), "nnz": int(frac.nnz), "rays": int(self.n_node * n_each)}
        return frac, info

    def solve(self, q_solar, frac, t_bound, knobs, leak_eps=None, leak_k=None):
        """Node temperatures from emission = absorbed solar + absorbed infrared + blanket leak, linear in sigma T^4, the boundary bodies at fixed temperature; GMRES on the device with a Jacobi preconditioner. A node with a through-thickness effective emittance leak_eps exchanges eps* A sigma (T_in^4 - T^4) with its body's interior at leak_k."""
        import cupy as cp
        import cupyx.scipy.sparse as css
        import cupyx.scipy.sparse.linalg as csl

        n, nb = self.n_node, self.n_bodies
        emit = self.node_eps * self.node_area
        g = css.diags(cp.asarray(emit)) @ frac
        w = g[:, :n].tocsr()
        xb = SIGMA * np.asarray(t_bound, dtype=np.float64) ** 4
        from_body = g[:, n:n + nb].toarray() @ cp.asarray(xb) if nb else cp.zeros(n)
        coef = np.zeros(n) if leak_eps is None else np.asarray(leak_eps, dtype=np.float64) * self.node_area
        x_in = np.zeros(n) if leak_k is None else SIGMA * np.nan_to_num(np.asarray(leak_k, dtype=np.float64)) ** 4
        if np.any((coef > 0) & (x_in <= 0)):
            raise ValueError("a node with a blanket leak needs its body's interior temperature")
        diag = cp.asarray(emit + coef)
        a = (css.diags(diag) - w.T).tocsr()
        from_leak = cp.asarray(coef * x_in)
        rhs = cp.asarray(q_solar) + from_body + from_leak
        # power reaches a node only from a source (sunlight, a set-point body or a leak) along the exchange; a node it never reaches has no defined
        # temperature and its block carries no right-hand side, so it is solved as zero and the reached block alone is factorised
        reached = self.reached(w, rhs)
        idx = cp.asarray(np.flatnonzero(reached))
        a_full = a
        a = a[idx][:, idx].tocsr()
        rhs_full, rhs = rhs, rhs[idx]
        diag = diag[idx]
        m = int(len(idx))
        if knobs["solver"] == "direct":
            # rows scaled by their diagonal, since voxel-cut sliver patches put emission coefficients eight decades apart; iterative refinement recovers lost digits
            scaled = (css.diags(1.0 / diag) @ a).tocsr()
            b = rhs / diag
            x = csl.spsolve(scaled, b)
            info = 0
            for step in range(int(os.environ.get("DT_SURFACE_REFINE_STEPS", "4"))):
                r = rhs - a @ x
                if float(cp.linalg.norm(r) / cp.linalg.norm(rhs)) <= knobs["solve_tol"]:
                    break
                x = x + csl.spsolve(scaled, r / diag)
                info = step + 1
        elif knobs["solver"] == "gmres":
            precond = csl.LinearOperator((m, m), matvec=lambda v: v / diag)
            x, info = csl.gmres(a, rhs, x0=rhs / diag, rtol=knobs["solve_tol"], atol=0.0, restart=int(os.environ.get("DT_SURFACE_GMRES_RESTART", "200")),
                                maxiter=int(os.environ.get("DT_SURFACE_GMRES_MAXITER", "1000")), M=precond)
        else:
            raise ValueError(f"DT_SURFACE_SOLVER must be direct or gmres, got {knobs['solver']!r}")
        full = cp.zeros(n)
        full[idx] = x
        x = full
        a, rhs = a_full, rhs_full
        residual = float(cp.linalg.norm(a @ x - rhs) / cp.linalg.norm(rhs))
        if residual > knobs["solve_tol"] * 10:
            raise RuntimeError(f"the {knobs['solver']} solve stopped (info {info}) at relative residual {residual:.2e} against {knobs['solve_tol']:.1e}")
        to_body = cp.asarray(g[:, n:n + nb].sum(axis=1)).ravel()
        to_space = g[:, self.n_cols - 2].toarray().ravel()
        unres = g[:, self.n_cols - 1].toarray().ravel()
        absorbed = float(cp.sum(cp.asarray(q_solar)))
        leak_in = float(cp.sum(from_leak - cp.asarray(coef) * x))
        bal = {"reached_nodes": int(reached.sum()), "unreached_nodes": int((~reached).sum()), "solar_absorbed_w": absorbed, "from_bodies_w": float(from_body.sum()), "leak_in_w": leak_in, "to_bodies_w": float(to_body @ x), "to_space_w": float(to_space @ x), "unresolved_w": float(unres @ x),
               "solve_residual": residual, "negative_nodes": int((x < 0).sum())}
        source = bal["solar_absorbed_w"] + bal["from_bodies_w"] + bal["leak_in_w"]
        bal["closure"] = (bal["to_space_w"] + bal["to_bodies_w"] + bal["unresolved_w"] - source) / max(abs(source), 1e-30)
        return cp.asnumpy(cp.maximum(x / SIGMA, 0.0) ** 0.25), bal

    @staticmethod
    def reached(w, rhs):
        """Nodes power can reach from a node with a source term, along the exchange's node-to-node couplings."""
        import scipy.sparse as sps
        from scipy.sparse.csgraph import breadth_first_order

        pattern = w.get().tocsr() if hasattr(w, "get") else sps.csr_matrix(w)
        sources = np.flatnonzero(rhs.get() > 0 if hasattr(rhs, "get") else np.asarray(rhs) > 0)
        n = pattern.shape[0]
        if not len(sources):
            return np.zeros(n, dtype=bool)
        # one virtual root joined to every source node gives every reached node in a single traversal
        rows = np.r_[pattern.nonzero()[0], np.full(len(sources), n)]
        cols = np.r_[pattern.nonzero()[1], sources]
        graph = sps.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1))
        order = breadth_first_order(graph, n, directed=True, return_predecessors=False)
        out = np.zeros(n + 1, dtype=bool)
        out[order] = True
        return out[:n]

    def sealed_cavities(self, frac):
        """Nodes of every group whose traced infrared never leaves it (no ray escapes, reaches a boundary or another node): a cavity sealed at the traced resolution, which has no steady state."""
        import scipy.sparse as sps
        from scipy.sparse.csgraph import connected_components

        f = (frac.get() if hasattr(frac, "get") else sps.csr_matrix(frac)).tocsr()
        n = self.n_node
        nodes = f[:, :n].tocoo()
        _, lab = connected_components(nodes.tocsr(), directed=True, connection="strong")
        cross = lab[nodes.row] != lab[nodes.col]
        out = np.asarray(f[:, n:].sum(axis=1)).ravel() + np.bincount(nodes.row[cross], weights=nodes.data[cross], minlength=n)
        comp_out = np.bincount(lab, weights=out)
        return np.flatnonzero(comp_out[lab] == 0)

    def enclosed_patches(self, frac, threshold):
        """Patches with a side whose infrared rays end unresolved more often than the threshold, the surfaces sealed inside another solid."""
        unresolved = frac[:, self.n_cols - 1].toarray().ravel()
        unresolved = unresolved.get() if hasattr(unresolved, "get") else np.asarray(unresolved)
        return np.unique(self.node_patch[unresolved > threshold])

    def reciprocity(self, frac):
        """Relative asymmetry of the node-to-node exchange: eps_i A_i G_ij should equal eps_j A_j G_ji to within ray noise."""
        import cupy as cp
        import cupyx.scipy.sparse as css

        g = (css.diags(cp.asarray(self.node_eps * self.node_area)) @ frac)[:, :self.n_node].tocsr()
        diff = g - g.T
        return float(cp.abs(diff.data).sum() / (2 * cp.abs(g.data).sum()))

    def face_temperatures(self, node_t, t_bound):
        """Temperature of each triangle's front and back side: its patch side's node, its body's set point, or NaN for an occluder or a side with no node."""
        front, back = np.full(len(self.tris), np.nan), np.full(len(self.tris), np.nan)
        solved = self.role == ROLE_SOLVED
        for side, out in ((0, front), (1, back)):
            node = self.node_of[self.tri_patch[solved], side]
            out[solved] = np.where(node >= 0, node_t[np.clip(node, 0, None)], np.nan)
        bnd = self.role == ROLE_BOUNDARY
        front[bnd] = back[bnd] = np.asarray(t_bound)[self.body[bnd]]
        return front, back

    def face_values(self, node_v, fill=np.nan):
        """Any per-node value carried to each triangle's front and back side, fill where the side has no node."""
        front, back = np.full(len(self.tris), fill, dtype=np.asarray(node_v).dtype if fill is not np.nan else np.float64), np.full(len(self.tris), fill, dtype=np.asarray(node_v).dtype if fill is not np.nan else np.float64)
        solved = self.role == ROLE_SOLVED
        for side, out in ((0, front), (1, back)):
            node = self.node_of[self.tri_patch[solved], side]
            out[solved] = np.where(node >= 0, np.asarray(node_v)[np.clip(node, 0, None)], fill)
        return front, back

    def merged_groups(self, merge_tri):
        """One unknown per node, except that both sides of a patch whose triangles are marked conductive share one: the isothermal limit of conduction through a thin sheet."""
        group = np.arange(self.n_node)
        solved = np.flatnonzero(self.role == ROLE_SOLVED)
        first = np.full(self.n_patch, -1, dtype=np.int64)
        first[self.tri_patch[solved][::-1]] = solved[::-1]
        both = np.asarray(merge_tri, dtype=bool)[first] & (self.node_of[:, 0] >= 0) & (self.node_of[:, 1] >= 0)
        group[self.node_of[both, 1]] = self.node_of[both, 0]
        return group

    def node_pairs(self, tri_pairs, consistent):
        """Node pairs across the shared edges of solved triangles in different patches, each side matched to the neighbour's side the same way the shared edge orients them."""
        t1, t2 = np.asarray(tri_pairs[:, 0]), np.asarray(tri_pairs[:, 1])
        keep = (self.role[t1] == ROLE_SOLVED) & (self.role[t2] == ROLE_SOLVED)
        t1, t2, cons = t1[keep], t2[keep], np.asarray(consistent)[keep]
        p1, p2 = self.tri_patch[t1], self.tri_patch[t2]
        keep = p1 != p2
        p1, p2, cons = p1[keep], p2[keep], cons[keep]
        out = []
        for s in (0, 1):
            a = self.node_of[p1, s]
            b = self.node_of[p2, np.where(cons, s, 1 - s)]
            ok = (a >= 0) & (b >= 0)
            out.append(np.c_[a[ok], b[ok]])
        return np.unique(np.sort(np.concatenate(out), axis=1), axis=0)

    def solve_v2(self, q_solar, frac, t_bound, knobs, group=None, leak_eps=None, leak_k=None, power=None, pairs=None, floor_k=0.0, log=None):
        """Steady state of the network in sigma T^4 with sides grouped into unknowns, sourced internal power (negative for electrical draw), a blanket leak, sides no source reaches merged
        along pairs into an edge-adjacent reached unknown (the isothermal limit of in-plane conduction), and reached unknowns below floor_k held there with the heater power reported."""
        import cupy as cp
        import cupyx.scipy.sparse as css
        import cupyx.scipy.sparse.linalg as csl
        import scipy.sparse as sps

        n, nb = self.n_node, self.n_bodies
        emit = self.node_eps * self.node_area
        coef = np.zeros(n) if leak_eps is None else np.asarray(leak_eps, dtype=np.float64) * self.node_area
        x_in = np.zeros(n) if leak_k is None else SIGMA * np.nan_to_num(np.asarray(leak_k, dtype=np.float64)) ** 4
        if np.any((coef > 0) & (x_in <= 0)):
            raise ValueError("a node with a blanket leak needs its body's interior temperature")
        p_int = np.zeros(n) if power is None else np.asarray(power, dtype=np.float64)
        q = np.asarray(q_solar, dtype=np.float64)
        if np.any(q + np.minimum(p_int, 0.0) < -1e-9 * max(1.0, float(np.abs(q).max()))):
            raise ValueError("an electrical draw exceeds the sunlight its node absorbs")
        g = css.diags(cp.asarray(emit)) @ frac
        w = g[:, :n].tocsr()
        xb = cp.asarray(SIGMA * np.asarray(t_bound, dtype=np.float64) ** 4)
        from_body = cp.asnumpy(g[:, n:n + nb] @ xb) if nb else np.zeros(n)
        rhs_side = q + from_body + coef * x_in + p_int
        a_side = (css.diags(cp.asarray(emit + coef)) - w.T).tocsr()
        w_host = w.get().tocsr()
        group = np.arange(n) if group is None else np.asarray(group).copy()
        merged_in_plane = np.zeros(n, dtype=bool)
        rounds = int(os.environ.get("DT_SURFACE_MERGE_ROUNDS", "64"))
        pairs = np.zeros((0, 2), dtype=np.int64) if pairs is None else np.asarray(pairs)
        held = {}
        floor_x = SIGMA * float(floor_k) ** 4
        for _floor_round in range(int(os.environ.get("DT_SURFACE_FLOOR_ROUNDS", "16"))):
            # sides no source reaches join an edge-adjacent unknown that is reached, one ring of neighbours per round
            for _merge in range(rounds):
                uniq, gid = np.unique(group, return_inverse=True)
                m = len(uniq)
                p = sps.csr_matrix((np.ones(n), (np.arange(n), gid)), shape=(n, m))
                wu = (p.T @ w_host @ p).tocsr()
                bu = p.T @ rhs_side
                hold_g = np.array([gid[k] for k in held], dtype=np.int64)
                hold_x = np.array([held[k] for k in held], dtype=np.float64)
                # a held unknown is a source to everything it radiates to
                src = bu > 0
                src[hold_g] = True
                reached_g = self.reached(wu, src.astype(np.float64))
                unreached_side = ~reached_g[gid]
                if not unreached_side.any() or not len(pairs):
                    break
                a, b = pairs[:, 0], pairs[:, 1]
                hop = (unreached_side[a] & ~unreached_side[b])
                hop_b = (unreached_side[b] & ~unreached_side[a])
                cand = np.r_[np.c_[a[hop], b[hop]], np.c_[b[hop_b], a[hop_b]]]
                if not len(cand):
                    break
                # each unreached unknown joins one reached neighbour, the first in pair order
                cand_g = np.c_[gid[cand[:, 0]], group[cand[:, 1]]]
                _, first = np.unique(cand_g[:, 0], return_index=True)
                rep_map = np.arange(n)
                rep_map[uniq[cand_g[first, 0]]] = cand_g[first, 1]
                merged_in_plane |= rep_map[group] != group
                group = rep_map[group]
            uniq, gid = np.unique(group, return_inverse=True)
            m = len(uniq)
            p_host = sps.csr_matrix((np.ones(n), (np.arange(n), gid)), shape=(n, m))
            p = css.csr_matrix(p_host)
            au = (p.T @ a_side @ p).tocsr()
            bu = cp.asarray(p_host.T @ rhs_side)
            hold_g = np.array([gid[k] for k in held], dtype=np.int64)
            hold_x = cp.asarray(np.array([held[k] for k in held], dtype=np.float64))
            free = np.ones(m, dtype=bool)
            free[hold_g] = False
            wu = (p_host.T @ w_host @ p_host).tocsr()
            src = (bu.get() > 0)
            src[hold_g] = True
            reached_g = self.reached(wu, src.astype(np.float64))
            cavity_g = self.lossless_groups(wu, p_host.T @ (emit + coef), free & reached_g)
            solve_g = free & reached_g & ~cavity_g
            fi, hi = cp.asarray(np.flatnonzero(solve_g)), cp.asarray(hold_g)
            a_ff = au[fi][:, fi].tocsr()
            rhs = bu[fi] - (au[fi][:, hi] @ hold_x if len(hold_g) else 0.0)
            diag = a_ff.diagonal()
            mf = int(len(fi))
            precond = csl.LinearOperator((mf, mf), matvec=lambda v, d=diag: v / d)
            y, info = csl.gmres(a_ff, rhs, x0=rhs / diag, rtol=knobs["solve_tol"], atol=0.0, restart=int(os.environ.get("DT_SURFACE_GMRES_RESTART", "200")),
                                maxiter=int(os.environ.get("DT_SURFACE_GMRES_MAXITER", "1000")), M=precond)
            # iterative refinement on the true residual, so the gate reads the residual of the system and not of the preconditioned one
            for _step in range(int(os.environ.get("DT_SURFACE_REFINE_STEPS", "4"))):
                r = rhs - a_ff @ y
                if float(cp.linalg.norm(r) / cp.linalg.norm(rhs)) <= knobs["solve_tol"]:
                    break
                dy, _ = csl.gmres(a_ff, r, x0=r / diag, rtol=knobs["solve_tol"], atol=0.0, restart=int(os.environ.get("DT_SURFACE_GMRES_RESTART", "200")),
                                  maxiter=int(os.environ.get("DT_SURFACE_GMRES_MAXITER", "1000")), M=precond)
                y = y + dy
            yu = cp.zeros(m)
            yu[fi] = y
            if len(hold_g):
                yu[hi] = hold_x
            below = np.flatnonzero(solve_g & (yu.get() < floor_x)) if floor_x > 0 else np.zeros(0, dtype=np.int64)
            if not len(below):
                break
            # a reached unknown below the floor is held there; its members keep one node as the key of the hold
            for g_ in below:
                held[int(np.flatnonzero(gid == g_)[0])] = floor_x
            if log:
                log(f"[surface solve] floor round {_floor_round}: {len(below)} unknowns below {floor_k} K held, {len(held)} held in all")
        r_all = au @ yu - bu
        resid = float(cp.linalg.norm(r_all[fi]) / cp.linalg.norm(rhs))
        if resid > knobs["solve_tol"] * 10:
            raise RuntimeError(f"the GMRES solve stopped (info {info}) at relative residual {resid:.2e} against {knobs['solve_tol']:.1e}")
        y_host, r_host, bu_host = yu.get(), r_all.get(), bu.get()
        emitted_u = au.diagonal().get() * y_host
        heater = np.where(~free, r_host, 0.0)
        # per-unknown balance: absorbed (solar, infrared, set points, leak in, power, heater) against emitted, over the larger of the two
        char = np.maximum(np.abs(emitted_u), np.abs(bu_host))
        rel = np.where(solve_g & (char > 0), np.abs(r_host) / np.where(char > 0, char, 1.0), 0.0)
        x_side = y_host[gid]
        to_body = cp.asnumpy(g[:, n:n + nb].sum(axis=1)).ravel() if nb else np.zeros(n)
        to_space = g[:, self.n_cols - 2].toarray().ravel().get()
        unres = g[:, self.n_cols - 1].toarray().ravel().get()
        cavity_side = cavity_g[gid] & free[gid]
        unreached_side = ~solve_g[gid] & free[gid] & ~cavity_side
        x_side = np.where(unreached_side | cavity_side, np.nan, x_side)
        xs = np.nan_to_num(x_side)
        bal = {"unknowns": m, "solved_unknowns": int(solve_g.sum()), "unreached_unknowns": int((free & ~reached_g).sum()), "unreached_nodes": int(unreached_side.sum()),
               "cavity_unknowns": int(cavity_g.sum()), "cavity_nodes": int(cavity_side.sum()), "cavity_area_m2": float(self.node_area[cavity_side].sum()),
               "unreached_area_m2": float(self.node_area[unreached_side].sum()), "in_plane_merged_nodes": int(merged_in_plane.sum()), "in_plane_merged_area_m2": float(self.node_area[merged_in_plane].sum()),
               "held_unknowns": int((~free).sum()), "held_area_m2": float(self.node_area[~free[gid]].sum()), "heater_w": float(heater.sum()),
               "solar_absorbed_w": float(q.sum()), "from_bodies_w": float(from_body.sum()), "leak_in_w": float((coef * (x_in - xs)).sum()), "power_w": float(p_int.sum()),
               "to_bodies_w": float(to_body @ xs), "to_space_w": float(to_space @ xs), "unresolved_w": float(unres @ xs),
               "solve_residual": resid, "negative_nodes": int((y_host[solve_g] < 0).sum()), "node_balance_max": float(rel.max()) if rel.size else 0.0, "gmres_info": int(info)}
        source = bal["solar_absorbed_w"] + bal["from_bodies_w"] + bal["leak_in_w"] + bal["power_w"] + bal["heater_w"]
        bal["closure"] = (bal["to_space_w"] + bal["to_bodies_w"] + bal["unresolved_w"] - source) / max(abs(source), 1e-30)
        node_t = np.maximum(x_side / SIGMA, 0.0) ** 0.25
        flags = {"in_plane": merged_in_plane & ~unreached_side & ~cavity_side, "floor": ~free[gid], "unreached": unreached_side, "cavity": cavity_side, "group": gid, "node_balance": rel[gid]}
        return node_t, bal, flags

    @staticmethod
    def lossless_groups(wu, emission, candidates):
        """Unknowns of every strongly connected group whose traced infrared never leaves it (no ray escapes, reaches a set point, leaks to an interior or reaches an unknown outside): a cavity at the traced resolution, which has no steady state."""
        from scipy.sparse.csgraph import connected_components

        wu = wu.tocsr()
        idx = np.flatnonzero(candidates)
        out = np.zeros(wu.shape[0], dtype=bool)
        if not len(idx):
            return out
        sub = wu[idx][:, idx].tocoo()
        _, lab = connected_components(sub.tocsr(), directed=True, connection="strong")
        emitted = np.asarray(emission, dtype=np.float64)[idx]
        to_any = np.asarray(wu[idx].sum(axis=1)).ravel()
        cross = lab[sub.row] != lab[sub.col]
        # a group's loss is what its members emit beyond what all unknowns absorb, plus what it sends to candidates in other groups
        loss = np.bincount(lab, weights=emitted - to_any) + np.bincount(lab[sub.row[cross]], weights=sub.data[cross], minlength=lab.max() + 1)
        # outside candidates that are not solved (held or unreached) count as a way out
        rest = np.asarray(wu[idx].sum(axis=1)).ravel() - np.asarray(wu[idx][:, idx].sum(axis=1)).ravel()
        loss += np.bincount(lab, weights=rest, minlength=lab.max() + 1)
        scale = np.bincount(lab, weights=emitted, minlength=lab.max() + 1)
        out[idx] = (loss <= 1e-12 * scale)[lab]
        return out


def edge_pairs(tris, owner, weld_m):
    """Pairs of triangles of the same owner that share a welded edge, and whether the shared edge runs opposite ways in the two, which makes their windings consistent."""
    t = np.asarray(tris, dtype=np.float64).reshape(-1, 3)
    _, vid = np.unique(np.round(t / weld_m).astype(np.int64), axis=0, return_inverse=True)
    f = vid.reshape(-1, 3)
    _, oid = np.unique(np.asarray(owner), return_inverse=True)
    tri = np.repeat(np.arange(len(f)), 3)
    a = f[:, [0, 1, 2]].ravel()
    b = f[:, [1, 2, 0]].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    forward = a < b
    key = np.c_[oid[tri], lo, hi]
    order = np.lexsort((hi, lo, oid[tri]))
    k = key[order]
    same = np.all(k[1:] == k[:-1], axis=1)
    i, j = order[:-1][same], order[1:][same]
    pairs = np.c_[tri[i], tri[j]]
    consistent = forward[i] != forward[j]
    keep = pairs[:, 0] != pairs[:, 1]
    return pairs[keep], consistent[keep]
