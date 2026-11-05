"""Monte Carlo radiative balance of a layered membrane shield on the GPU with NVIDIA Warp: specular coatings, solar and infrared rays traced through the layer stack and the bodies around it, and one linear solve for every patch temperature."""

import os

import numpy as np
import warp as wp

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant, W m^-2 K^-4 (CODATA 2018 exact derivation)


def thermal_knobs(run_mode):
    """Knobs of the thermal solve, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"patch_m": float(os.environ.get("DT_THERMAL_PATCH_M", "0.125" if full else "1.5")),  # patch edge in the layer plane
            "solar_rays": int(float(os.environ.get("DT_THERMAL_SOLAR_RAYS", "4e6" if full else "2e5"))),
            "ir_rays": int(float(os.environ.get("DT_THERMAL_IR_RAYS_PER_FACE", "4096" if full else "256"))),  # infrared rays per patch face
            "max_bounces": int(os.environ.get("DT_THERMAL_MAX_BOUNCES", "400")),  # bounces before a ray is counted as unresolved
            "offset_m": float(os.environ.get("DT_THERMAL_RAY_OFFSET_M", "1e-5")),
            "beam_lead_m": float(os.environ.get("DT_THERMAL_BEAM_LEAD_M", "1.0")),  # beam start distance before the stack's nearest point
            "batch_rays": int(float(os.environ.get("DT_THERMAL_BATCH_RAYS", "3e7"))),  # infrared rays traced per device batch
            "solve_tol": float(os.environ.get("DT_THERMAL_SOLVE_TOL", "1e-13")),  # GMRES relative residual
            "seed": int(os.environ.get("DT_SEED", "50"))}


def load_meshes(scene, roots):
    """World-space points and fan-triangulated faces of every mesh under each root prim of a USD scene, one (points, triangles) pair per root."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(scene))
    out = []
    for root_path in roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            raise LookupError(f"{root_path} is not a prim of {scene}")
        pts_all, tris_all, base = [], [], 0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(prim)
            pts = np.array(m.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.array(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            idx = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            pts = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            fan = [np.c_[np.full(c - 2, idx[s]), idx[s + 1:s + c - 1], idx[s + 2:s + c]] for s, c in zip(starts, counts, strict=True) if c >= 3]
            pts_all.append(pts)
            tris_all.append(np.concatenate(fan) + base)
            base += len(pts)
        if not pts_all:
            raise LookupError(f"{root_path} holds no mesh")
        out.append((np.concatenate(pts_all), np.concatenate(tris_all)))
    return out


def stack_frame(points):
    """Centroid, long axis, short axis and normal of the first layer, the normal pointing away from the Sun side (towards the later layers)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[2] * np.sign(vt[2][2])
    return c, vt[0], np.cross(n, vt[0]), n


def tri_geometry(pts, tris):
    """Areas, unit normals and centroids of triangles."""
    a, b, d = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cr = np.cross(b - a, d - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return area, cr / np.maximum(2 * area, 1e-30)[:, None], (a + b + d) / 3


def patches(layers, frame, size):
    """Patch id of every layer triangle: cells of the given edge in the layer plane, numbered per layer; also triangle areas, normals, layers and centroids."""
    c, e1, e2, _ = frame
    tri_patch, areas, normals, layer_of, centres = [], [], [], [], []
    base = 0
    for i, (pts, tris) in enumerate(layers):
        area, nrm, cen = tri_geometry(pts, tris)
        cell = np.floor(np.c_[(cen - c) @ e1, (cen - c) @ e2] / size).astype(np.int64)
        _, ids = np.unique(cell, axis=0, return_inverse=True)
        tri_patch.append(ids.ravel() + base)
        base += int(ids.max()) + 1
        areas.append(area)
        normals.append(nrm)
        layer_of.append(np.full(len(tris), i))
        centres.append(cen)
    return np.concatenate(tri_patch), np.concatenate(areas), np.concatenate(normals), np.concatenate(layer_of), np.concatenate(centres), base


@wp.func
def _side_props(face: int, d: wp.vec3, tri_n: wp.array(dtype=wp.vec3), sunward: wp.array(dtype=wp.int32), slot: wp.array(dtype=wp.int32),
                prop_sun: wp.array(dtype=float), prop_space: wp.array(dtype=float)):
    # the face struck is the one the incoming ray meets; a triangle whose normal points sunward shows its sun side to rays travelling against that normal
    hit_front = wp.dot(d, tri_n[face]) < 0.0
    sun_side = hit_front == (sunward[face] != 0)
    li = slot[face]
    if sun_side:
        return prop_sun[li]
    return prop_space[li]


@wp.kernel
def _trace(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), weight: wp.float64, tri_n: wp.array(dtype=wp.vec3), sunward: wp.array(dtype=wp.int32),
           slot: wp.array(dtype=wp.int32), tri_bin: wp.array(dtype=wp.int32), absorb_sun: wp.array(dtype=float), absorb_space: wp.array(dtype=float), row: wp.array(dtype=wp.int32),
           n_cols: int, max_bounces: int, offset: float, seed: int, tally: wp.array(dtype=wp.float64), first_hit: wp.array(dtype=wp.float64)):
    # float64 tallies: millions of small weights summed in float32 lose a few percent to rounding; the last two columns of a row are escaped and unresolved
    tid = wp.tid()
    state = wp.rand_init(seed, tid)
    o = origins[tid]
    d = dirs[tid]
    base = row[tid] * n_cols
    for bounce in range(max_bounces):
        q = wp.mesh_query_ray(mesh, o, d, 1.0e6)
        if not q.result:
            wp.atomic_add(tally, base + n_cols - 2, weight)
            return
        if bounce == 0:
            wp.atomic_add(first_hit, 0, weight)
        f = q.face
        p = _side_props(f, d, tri_n, sunward, slot, absorb_sun, absorb_space)
        # the hit point from barycentric coordinates lies on the film; o + t d carries the float32 error of t, which can put it behind the film
        x = wp.mesh_eval_position(mesh, f, q.u, q.v)
        if wp.randf(state) < p:
            wp.atomic_add(tally, base + tri_bin[f], weight)
            return
        nf = -wp.sign(wp.dot(d, tri_n[f])) * tri_n[f]
        d = d - 2.0 * wp.dot(d, nf) * nf
        o = x + offset * nf
    wp.atomic_add(tally, base + n_cols - 1, weight)


@wp.kernel
def _trace_bins(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), tri_n: wp.array(dtype=wp.vec3), sunward: wp.array(dtype=wp.int32),
                slot: wp.array(dtype=wp.int32), tri_bin: wp.array(dtype=wp.int32), absorb_sun: wp.array(dtype=float), absorb_space: wp.array(dtype=float),
                n_cols: int, max_bounces: int, offset: float, seed: int, stream: int, out_bin: wp.array(dtype=wp.int32)):
    # each ray records the bin that absorbs it (n_cols - 2 escaped, n_cols - 1 unresolved); the reduction to an exchange matrix happens on the device afterwards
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
        p = _side_props(f, d, tri_n, sunward, slot, absorb_sun, absorb_space)
        x = wp.mesh_eval_position(mesh, f, q.u, q.v)
        if wp.randf(state) < p:
            out_bin[tid] = tri_bin[f]
            return
        nf = -wp.sign(wp.dot(d, tri_n[f])) * tri_n[f]
        d = d - 2.0 * wp.dot(d, nf) * nf
        o = x + offset * nf
    out_bin[tid] = n_cols - 1


class Stack:
    """The restacked layers and the bodies around them as Warp meshes. Boundary bodies hold a fixed temperature and are opaque to sunlight and infrared; occluders only cast solar shadows."""

    def __init__(self, layers, frame, patch_m, boundaries=(), occluders=(), device="cuda:0"):
        self.layers, self.frame, self.device = layers, frame, device
        self.n_layers, self.n_bound = len(layers), len(boundaries)
        self.tri_patch, self.areas, self.normals, self.layer_of, self.centres, self.n_patch = patches(layers, frame, patch_m)
        self.patch_area = np.bincount(self.tri_patch, weights=self.areas, minlength=self.n_patch)
        self.patch_layer = np.zeros(self.n_patch, dtype=np.int64)
        self.patch_layer[self.tri_patch] = self.layer_of
        self.patch_centre = np.stack([np.bincount(self.tri_patch, weights=self.areas * self.centres[:, k], minlength=self.n_patch) for k in range(3)], axis=1) / self.patch_area[:, None]
        # faces in order: layers, boundary bodies, occluders; the infrared mesh is the prefix without occluders
        parts = [(p, t, i, None) for i, (p, t) in enumerate(layers)] + [(p, t, self.n_layers + b, self.n_patch + b) for b, (p, t) in enumerate(boundaries)]
        parts += [(p, t, self.n_layers + self.n_bound, self.n_patch + self.n_bound) for p, t in occluders]
        pts, tris, slot, tbin, offs = [], [], [], [], 0
        for k, (p, t, s, b) in enumerate(parts):
            pts.append(p)
            tris.append(t + offs)
            offs += len(p)
            slot.append(np.full(len(t), s))
            tbin.append(np.full(len(t), b) if b is not None else self.tri_patch[sum(len(lt) for _, lt in layers[:k]):sum(len(lt) for _, lt in layers[:k + 1])])
        self.pts_host, self.tris_host = np.concatenate(pts), np.concatenate(tris)
        self.slot, self.tri_bin = np.concatenate(slot), np.concatenate(tbin)
        self.all_area, self.all_normals, _ = tri_geometry(self.pts_host, self.tris_host)
        self.n_layer_tris = len(self.tri_patch)
        self.n_ir_tris = self.n_layer_tris + sum(len(t) for _, t in boundaries)
        self.sunward = (self.all_normals @ -frame[3] > 0).astype(np.int32)
        self.points = wp.array(self.pts_host.astype(np.float32), dtype=wp.vec3, device=device)
        self.solar_mesh = wp.Mesh(points=self.points, indices=wp.array(self.tris_host.ravel().astype(np.int32), dtype=int, device=device))
        self.ir_mesh = wp.Mesh(points=self.points, indices=wp.array(self.tris_host[:self.n_ir_tris].ravel().astype(np.int32), dtype=int, device=device))
        self.tri_n = wp.array(self.all_normals.astype(np.float32), dtype=wp.vec3, device=device)
        self.w_sunward = wp.array(self.sunward, dtype=wp.int32, device=device)
        self.w_slot = wp.array(self.slot.astype(np.int32), dtype=wp.int32, device=device)
        self.w_bin = wp.array(self.tri_bin.astype(np.int32), dtype=wp.int32, device=device)

    def trace(self, mesh, origins, dirs, weight, absorb_sun, absorb_space, rows, n_rows, knobs, seed):
        """Trace rays; return the absorbed weight by (row, patch or body bin) with an escaped and an unresolved column, and the first-hit total."""
        n_cols = self.n_patch + self.n_bound + 3
        tally = wp.zeros(n_rows * n_cols, dtype=wp.float64, device=self.device)
        hit = wp.zeros(1, dtype=wp.float64, device=self.device)
        wp.launch(_trace, dim=len(origins), inputs=[mesh.id, wp.array(origins.astype(np.float32), dtype=wp.vec3, device=self.device), wp.array(dirs.astype(np.float32), dtype=wp.vec3, device=self.device),
                                                    wp.float64(weight), self.tri_n, self.w_sunward, self.w_slot, self.w_bin, wp.array(np.asarray(absorb_sun, dtype=np.float32), dtype=float, device=self.device),
                                                    wp.array(np.asarray(absorb_space, dtype=np.float32), dtype=float, device=self.device), wp.array(rows.astype(np.int32), dtype=wp.int32, device=self.device),
                                                    n_cols, knobs["max_bounces"], knobs["offset_m"], seed, tally, hit], device=self.device)
        return tally.numpy().reshape(n_rows, n_cols).astype(np.float64), float(hit.numpy()[0])

    def solar(self, sun_dir, irradiance, alpha_sun, alpha_space, knobs):
        """Absorbed solar power of every layer patch from a uniform beam along sun_dir (pointing from the Sun); bodies absorb what reaches them."""
        rng = np.random.default_rng(knobs["seed"])
        d = sun_dir / np.linalg.norm(sun_dir)
        a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        pa, pb = self.pts_host @ a, self.pts_host @ b
        lo, hi = np.array([pa.min(), pb.min()]), np.array([pa.max(), pb.max()])
        n = knobs["solar_rays"]
        uv = lo + rng.random((n, 2)) * (hi - lo)
        # a point is its beam-plane coordinates plus a distance along the beam; rays start just before the scene's nearest point so hit distances stay short in float32
        far = float((self.pts_host @ d).min()) - knobs["beam_lead_m"]
        start = uv[:, :1] * a + uv[:, 1:] * b + far * d
        beam = irradiance * float(np.prod(hi - lo))
        n_slots = self.n_layers + self.n_bound + 1
        a_sun = np.r_[alpha_sun, np.ones(n_slots - self.n_layers)]
        a_space = np.r_[alpha_space, np.ones(n_slots - self.n_layers)]
        tally, hit = self.trace(self.solar_mesh, start, np.repeat(d[None], n, axis=0), beam / n, a_sun, a_space, np.zeros(n), 1, knobs, knobs["seed"])
        t = tally[0]
        info = {"intercepted_w": hit, "beam_w": beam, "layers_w": float(t[:self.n_patch].sum()), "boundaries_w": t[self.n_patch:self.n_patch + self.n_bound].tolist(),
                "occluders_w": float(t[self.n_patch + self.n_bound]), "escaped_w": float(t[-2]), "unresolved_w": float(t[-1])}
        info["ray_closure"] = (beam - t.sum()) / beam
        return t[:self.n_patch], info

    def emitters(self):
        """Every layer patch as a contiguous run of a patch-sorted triangle list; returns the order and the run starts and ends."""
        order = np.argsort(self.tri_patch, kind="stable")
        owner = self.tri_patch[order]
        return order, np.searchsorted(owner, np.arange(self.n_patch)), np.searchsorted(owner, np.arange(self.n_patch), side="right")

    def _emission_batch(self, rows, counts, em, knobs, rng):
        """Cosine-weighted infrared rays on the device for a batch of patch-face rows (row 2 patch + side, side 0 the sun side)."""
        import cupy as cp
        order, starts, ends = em
        ends_c = cp.cumsum(cp.asarray(counts, dtype=cp.int64))
        ray_row = cp.asarray(rows, dtype=cp.int64)[cp.searchsorted(ends_c, cp.arange(int(ends_c[-1]), dtype=cp.int64), side="right")]
        emitter = ray_row // 2
        lo, hi = cp.asarray(starts)[emitter], cp.asarray(ends)[emitter]
        area = cp.asarray(self.all_area[order])
        cum = cp.concatenate([cp.zeros(1), cp.cumsum(area)])
        # area-weighted pick inside the emitter's run: a uniform draw between its cumulative bounds, located by binary search
        target = cum[lo] + rng.random(len(ray_row)) * (cum[hi] - cum[lo])
        pos = cp.clip(cp.searchsorted(cum, target, side="right") - 1, lo, hi - 1)
        tri = cp.asarray(order)[pos]
        tris = cp.asarray(self.tris_host)[tri]
        pts = cp.asarray(self.pts_host)
        su, r2 = cp.sqrt(rng.random(len(tri))), rng.random(len(tri))
        x = (1 - su)[:, None] * pts[tris[:, 0]] + (su * (1 - r2))[:, None] * pts[tris[:, 1]] + (su * r2)[:, None] * pts[tris[:, 2]]
        nt = cp.asarray(self.all_normals)[tri]
        sunward = cp.asarray(self.sunward)[tri] != 0
        # the side normal points out of the face being emitted from
        ns = nt * cp.where(sunward == (ray_row % 2 == 0), 1.0, -1.0)[:, None]
        helper = cp.where((cp.abs(ns[:, 2]) < 0.9)[:, None], cp.asarray([[0.0, 0.0, 1.0]]), cp.asarray([[1.0, 0.0, 0.0]]))
        tang = cp.cross(ns, helper)
        tang /= cp.linalg.norm(tang, axis=1, keepdims=True)
        bit = cp.cross(ns, tang)
        phi, ct = 2 * cp.pi * rng.random(len(tri)), cp.sqrt(rng.random(len(tri)))
        st = cp.sqrt(1 - ct**2)
        dirs = (st * cp.cos(phi))[:, None] * tang + (st * cp.sin(phi))[:, None] * bit + ct[:, None] * ns
        return (x + knobs["offset_m"] * ns).astype(cp.float32), dirs.astype(cp.float32), ray_row

    def exchange(self, eps_sun, eps_space, eps_bound, knobs, log=None):
        """Sparse fraction of each patch face's rays absorbed by every patch and body, with escaped and unresolved columns, traced in device batches and reduced on the device; the bodies do not emit rays, their coupling follows by reciprocity in solve."""
        import cupy as cp
        import cupyx.scipy.sparse as css
        n, nb = self.n_patch, self.n_bound
        n_rows, n_cols = 2 * n, n + nb + 3
        counts = np.full(n_rows, knobs["ir_rays"])
        em = self.emitters()
        e_sun = wp.array(np.r_[eps_sun, eps_bound, 1.0].astype(np.float32), dtype=float, device=self.device)
        e_space = wp.array(np.r_[eps_space, eps_bound, 1.0].astype(np.float32), dtype=float, device=self.device)
        rng = cp.random.default_rng(knobs["seed"] + 1)
        # rows go to batches whole, so a row's keys never span two batches and the batch reductions only concatenate
        bounds = np.searchsorted(np.cumsum(counts), np.arange(knobs["batch_rays"], counts.sum() + knobs["batch_rays"], knobs["batch_rays"]), side="right")
        edges = np.unique(np.r_[0, np.clip(bounds, 1, n_rows), n_rows])
        keys, vals, stream = [], [], 0
        for k in range(len(edges) - 1):
            rows = np.arange(edges[k], edges[k + 1])
            o, d, ray_row = self._emission_batch(rows, counts[rows], em, knobs, rng)
            out = wp.empty(len(o), dtype=wp.int32, device=self.device)
            wp.launch(_trace_bins, dim=len(o), inputs=[self.ir_mesh.id, wp.from_dlpack(o, dtype=wp.vec3), wp.from_dlpack(d, dtype=wp.vec3), self.tri_n, self.w_sunward, self.w_slot, self.w_bin,
                                                         e_sun, e_space, n_cols, knobs["max_bounces"], knobs["offset_m"], knobs["seed"] + 2, stream, out], device=self.device)
            stream += len(o)
            u, c = cp.unique(ray_row * n_cols + cp.from_dlpack(out).astype(cp.int64), return_counts=True)
            keys.append(u)
            vals.append(c)
            if log:
                log(f"rows {edges[k]}-{edges[k + 1]} of {n_rows}: {len(o)} rays, {len(u)} non-zero entries")
            del o, d, ray_row, out
        key, val = cp.concatenate(keys), cp.concatenate(vals).astype(cp.float64)
        r, c = key // n_cols, key % n_cols
        frac = css.csr_matrix((val / cp.asarray(counts, dtype=cp.float64)[r], (r, c)), shape=(n_rows, n_cols))
        row_sum = cp.asarray(frac.sum(axis=1)).ravel()
        escaped = frac[:2 * n, n_cols - 2].toarray().ravel()
        info = {"escaped_frac": float(escaped.mean()), "unresolved_frac": float(frac[:, n_cols - 1].toarray().max()), "ray_closure": float(cp.abs(row_sum - 1.0).max()),
                "nnz": int(frac.nnz), "rays": int(counts.sum()), "batches": len(edges) - 1}
        return frac, info

    def _couplings(self, frac, eps_sun, eps_space):
        """Patch-to-patch coupling W (power absorbed by j per unit sigma T^4 of i), the face emission and the per-patch losses to bodies, space and unresolved rays."""
        import cupy as cp
        import cupyx.scipy.sparse as css
        n = self.n_patch
        eps = np.stack([np.asarray(eps_sun)[self.patch_layer], np.asarray(eps_space)[self.patch_layer]], axis=1)
        emit = eps * self.patch_area[:, None]  # power per unit sigma T^4 leaving each patch face
        side = css.csr_matrix((cp.asarray(emit.ravel()), (cp.repeat(cp.arange(n), 2), cp.arange(2 * n))), shape=(n, 2 * n))
        g = side @ frac[:2 * n]
        return g[:, :n].tocsr(), emit, g

    def solve(self, q_solar, frac, eps_sun, eps_space, t_bound, knobs=None):
        """Patch temperatures from emission = absorbed solar + absorbed infrared, linear in sigma T^4, with the boundary bodies at fixed temperature; GMRES on the device with a Jacobi preconditioner."""
        import cupy as cp
        import cupyx.scipy.sparse as css
        import cupyx.scipy.sparse.linalg as csl
        n, nb = self.n_patch, self.n_bound
        tol = float(os.environ.get("DT_THERMAL_SOLVE_TOL", "1e-13")) if knobs is None else knobs["solve_tol"]
        w, emit, g = self._couplings(frac, eps_sun, eps_space)
        n_cols = frac.shape[1]
        # by reciprocity a body at fixed temperature delivers to a patch what the patch's own rays find it absorbing, eps_b A_b G_bj = eps_j A_j G_jb, so a sliver patch is as well sampled as a whole one
        xb = SIGMA * np.asarray(t_bound, dtype=np.float64) ** 4
        from_body = g[:, n:n + nb].toarray() @ cp.asarray(xb) if nb else cp.zeros(n)
        diag = cp.asarray(emit.sum(axis=1))
        a = (css.diags(diag) - w.T).tocsr()
        rhs = cp.asarray(q_solar) + from_body
        precond = csl.LinearOperator((n, n), matvec=lambda v: v / diag)
        x, info = csl.gmres(a, rhs, x0=rhs / diag, rtol=tol, atol=0.0, restart=int(os.environ.get("DT_THERMAL_GMRES_RESTART", "200")), maxiter=int(os.environ.get("DT_THERMAL_GMRES_MAXITER", "1000")), M=precond)
        residual = float(cp.linalg.norm(a @ x - rhs) / cp.linalg.norm(rhs))
        if info != 0 and residual > tol * 10:
            raise RuntimeError(f"GMRES stopped with info {info} at relative residual {residual:.2e} against {tol:.1e}")
        to_body = cp.asarray(g[:, n:n + nb].sum(axis=1)).ravel()
        to_space = g[:, n_cols - 2].toarray().ravel()
        unres = g[:, n_cols - 1].toarray().ravel()
        temp = cp.maximum(x / SIGMA, 0.0) ** 0.25
        bal = {"solar_absorbed_w": float(cp.sum(rhs - from_body)), "from_bodies_w": float(from_body.sum()), "to_bodies_w": float(to_body @ x), "to_space_w": float(to_space @ x),
               "unresolved_w": float(unres @ x), "solve_residual": residual}
        bal["closure"] = (bal["to_space_w"] + bal["to_bodies_w"] + bal["unresolved_w"] - bal["solar_absorbed_w"] - bal["from_bodies_w"]) / bal["solar_absorbed_w"]
        bal["negative_patches"] = int((x < 0).sum())
        return cp.asnumpy(temp), bal

    def reciprocity(self, frac, eps_sun, eps_space):
        """Relative asymmetry of the patch-to-patch exchange: emitted power times absorbed fraction should be symmetric, eps_i A_i G_ij = eps_j A_j G_ji, to within ray noise."""
        import cupy as cp
        w, _, _ = self._couplings(frac, eps_sun, eps_space)
        diff = w - w.T
        return float(cp.abs(diff.data).sum() / (2 * cp.abs(w.data).sum()))
