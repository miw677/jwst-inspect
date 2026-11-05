"""A target's complete surface thermal model over its bracket: per-class coating cases from sourced table rows, per-face roles, coatings, blanket leaks, internal power and electrical draw, the surfaces sealed inside other solids, and one grouped solve per case on the NVIDIA Warp surface network."""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from dtlib import thermal_surface as ts

CASES = ("cold", "reference", "hot")


def class_rows(tables: dict[str, dict[str, pd.DataFrame]], spec: list[dict]) -> pd.DataFrame:
    """Candidate rows of one class: each selector names a source report, a table and optionally an item pattern (full match) and a minimum gauge in mil."""
    picks = []
    for sel in spec:
        t = tables[sel["source"]][sel["table"]].copy()
        if "item" in sel:
            t = t[t["item"].map(lambda s, pat=sel["item"]: re.fullmatch(pat, s) is not None)]
        if "min_mil" in sel:
            mil = t["item"].map(lambda s: float(m.group(1)) if (m := re.match(r"^([0-9.]+)\s*mil", re.sub(r"rail", "mil", re.sub(r"^\]", "1", re.sub(r"^!\s*0", "10", s))))) else np.nan)
            t = t[mil >= sel["min_mil"]]
        if not len(t):
            raise ValueError(f"selector {sel} takes no row")
        picks.append(t.assign(source=sel["source"], table=sel["table"]))
    return pd.concat(picks, ignore_index=True)


def coating_cases(rows: pd.DataFrame) -> dict[str, dict]:
    """The coldest pairing (lowest absorptance over emittance at the rows' range ends), the reference row at the lower median of the mid-value ratio, and the hottest pairing."""
    cold = rows.alpha_lo / rows.eps_hi
    hot = rows.alpha_hi / rows.eps_lo
    mid = (rows.alpha_s / rows.epsilon_n).sort_values(kind="stable")
    i_cold, i_hot, i_ref = int(cold.idxmin()), int(hot.idxmax()), int(mid.index[(len(mid) - 1) // 2])

    def pick(i, a, e):
        r = rows.loc[i]
        return {"source": r.source, "table": r.table, "item": r["item"], "line": int(r.line), "alpha_s": float(a), "epsilon_n": float(e), "ratio": float(a / e), "candidates": int(len(rows))}

    return {"cold": pick(i_cold, rows.alpha_lo[i_cold], rows.eps_hi[i_cold]), "reference": pick(i_ref, rows.alpha_s[i_ref], rows.epsilon_n[i_ref]), "hot": pick(i_hot, rows.alpha_hi[i_hot], rows.eps_lo[i_hot])}


class TargetModel:
    """Per-face model of one target: solved triangles carry their class's case coating on each real side, set-point triangles their temperature and emittance at each bracket end."""

    def __init__(self, name, tris, owner, material, role, body, side_sign, coats, bound_eps, t_bound, kind, interior, power, draw, weld_m, boundary_reflects=None, untraced=None):
        # coats: {case: (alpha, eps)} per triangle for solved classes; bound_eps, boundary_reflects: {end: (front, back)} per triangle; t_bound: {end: per-body temperatures}; kind: per-triangle class kind
        self.name, self.tris, self.owner, self.material = name, np.asarray(tris, dtype=np.float64), np.asarray(owner), np.asarray(material)
        self.role, self.body, self.side_sign = np.asarray(role), np.asarray(body), np.asarray(side_sign)
        self.coats, self.bound_eps, self.t_bound = coats, bound_eps, t_bound
        self.kind, self.interior, self.power, self.draw = np.asarray(kind), interior, power, draw
        self.area = 0.5 * np.linalg.norm(np.cross(self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0]), axis=1)
        self.enclosed = np.zeros(len(self.tris), dtype=bool)
        self.cavity = np.zeros((len(self.tris), 2), dtype=bool)
        self.boundary_reflects = boundary_reflects
        self.untraced = untraced
        self.pairs, self.consistent = ts.edge_pairs(self.tris, self.owner, weld_m)

    def coat(self, case, end):
        """Per-face (alpha_front, alpha_back, eps_front, eps_back) of one coating case and set-point end, a closed solid's inner side and a sealed cavity's side carrying none."""
        a, e = self.coats[case]
        solved = self.role == ts.ROLE_SOLVED
        af, ab = np.where(solved, a, 0.0), np.where(solved, a, 0.0)
        ef, eb = np.where(solved, e, 0.0), np.where(solved, e, 0.0)
        inner_back, inner_front = solved & (self.side_sign == 1), solved & (self.side_sign == -1)
        ab[inner_back] = eb[inner_back] = 0.0
        af[inner_front] = ef[inner_front] = 0.0
        bnd = self.role == ts.ROLE_BOUNDARY
        bef, beb = self.bound_eps[end]
        ef[bnd], eb[bnd] = bef[bnd], beb[bnd]
        if self.boundary_reflects is not None:
            ra, rb = self.boundary_reflects[end]
            af[bnd], ab[bnd] = ra[bnd], rb[bnd]
        ab[self.cavity[:, 1]] = eb[self.cavity[:, 1]] = 0.0
        af[self.cavity[:, 0]] = ef[self.cavity[:, 0]] = 0.0
        return af, ab, ef, eb

    def network(self, case, end, patch_m):
        """The surface network of one case at one patch edge, with the sealed surfaces as occluders."""
        r = np.where(self.enclosed, ts.ROLE_OCCLUDER, self.role)
        af, ab, ef, eb = self.coat(case, end)
        reflects = None if self.boundary_reflects is None else np.ones(len(self.tris), dtype=bool)
        return ts.SurfaceNetwork(self.tris, r, self.body, af, ab, ef, eb, patch_m, len(self.t_bound[end]), boundary_reflects=reflects, untraced=self.untraced)

    def seal(self, knobs, enclosed_frac, rounds, log=print):
        """Rebuild the reference network until no patch side is sealed inside another solid and no group of sides traps its own infrared; returns the rows of each round."""
        out = []
        for rnd in range(rounds):
            net = self.network("reference", "reference", knobs["patch_m"])
            frac, xinfo = net.exchange(knobs)
            sealed = net.enclosed_patches(frac, enclosed_frac)
            tri_sealed = np.isin(net.tri_patch, sealed) & (net.role == ts.ROLE_SOLVED)
            cavity = net.sealed_cavities(frac)
            side_cav = np.zeros((net.n_patch, 2), dtype=bool)
            side_cav[net.node_patch[cavity], net.node_side[cavity]] = True
            solved = net.role == ts.ROLE_SOLVED
            tri_cav = np.zeros((len(self.tris), 2), dtype=bool)
            tri_cav[solved] = side_cav[net.tri_patch[solved]]
            row = {"target": self.name, "round": rnd, **net.describe(), "unresolved_frac_max": xinfo["unresolved_frac_max"], "sealed_patches": int(len(sealed)), "sealed_triangles": int(tri_sealed.sum()),
                   "sealed_area_m2": float(self.area[tri_sealed].sum()), "cavity_sides": int(len(cavity)), "cavity_side_area_m2": float(net.node_area[cavity].sum()), "sealed_owners": sorted(set(self.owner[tri_sealed]) | set(self.owner[tri_cav.any(axis=1)]))[:8]}
            log(f"[{self.name} sealed] round {rnd}: {row}")
            out.append(row)
            if not len(sealed) and not len(cavity):
                return out
            self.enclosed |= tri_sealed
            self.cavity |= tri_cav
        raise RuntimeError(f"{self.name}: sealed surfaces remain after {rounds} rounds")

    def node_first_tri(self, net):
        """One solved triangle of each node's patch."""
        solved = np.flatnonzero(net.role == ts.ROLE_SOLVED)
        first = np.full(net.n_patch, -1, dtype=np.int64)
        first[net.tri_patch[solved][::-1]] = solved[::-1]
        return first[net.node_patch]

    def groups(self, net):
        """Unknown of every node: both sides of a conductive sheet share one, and every outward conductive patch of one closed part (one prim, whatever coating each face carries) shares one, the isothermal limit of conduction through and along a metal, paint or composite part."""
        group = net.merged_groups(self.kind == "conductive")
        if os.environ.get("DT_SURFACE_ISOTHERMAL_PARTS", "1") != "1":
            return group
        tri = self.node_first_tri(net)
        parts = self.part_key if getattr(self, "part_key", None) is not None else self.owner  # an assembly of prims conducting as one part, else each prim
        # an open conductive sheet joins its part only inside a configured assembly; elsewhere each of its patches stays its own unknown
        assembled = np.asarray(parts[tri] != self.owner[tri], dtype=bool)
        part = (self.kind[tri] == "conductive") & ((self.side_sign[tri] != 0) | assembled)
        if part.any():
            key = pd.factorize(parts[tri][part])[0]
            nodes = np.flatnonzero(part)
            rep = np.full(key.max() + 1, -1, dtype=np.int64)
            rep[key[::-1]] = nodes[::-1]
            group[nodes] = rep[key]
        return group

    def solve(self, net, frac, sun_dir, irradiance, knobs, end, leak_eps, power_end, draw_end, floor_k, log=None):
        """One case: sunlight along sun_dir, the coating case the network carries, the blanket leak at leak_eps to each body's interior at the set-point end, internal power and draw at their ends, and the floor."""
        q, sinfo = net.solar(sun_dir, irradiance, knobs)
        tri = self.node_first_tri(net)
        k_in = self.interior[end][tri]
        blanket = self.kind[tri] == "blanket"
        leak = np.where(blanket & np.isfinite(k_in), leak_eps, 0.0)
        p = np.zeros(net.n_node)
        for spec in self.power:
            m = spec["mask"][tri]
            if not m.any():
                raise ValueError(f"power {spec['name']} reaches no node")
            p[m] += spec[power_end] * net.node_area[m] / net.node_area[m].sum()
        drawn = 0.0
        for spec in self.draw:
            m = spec["mask"][tri]
            absorbed = float(q[m].sum())
            if spec[draw_end] >= absorbed:
                raise ValueError(f"draw {spec['name']} of {spec[draw_end]} W exceeds the {absorbed:.1f} W its cells absorb")
            p[m] -= spec[draw_end] * q[m] / absorbed
            drawn += spec[draw_end]
        group = self.groups(net)
        pairs = net.node_pairs(self.pairs, self.consistent)
        node_t, bal, flags = net.solve_v2(q, frac, self.t_bound[end], knobs, group=group, leak_eps=leak, leak_k=k_in, power=p, pairs=pairs, floor_k=floor_k, log=log)
        bal.update({f"solar_{k}": v for k, v in sinfo.items() if not isinstance(v, list)})
        bal["drawn_w"] = drawn
        flags["leak"] = leak > 0
        flags["power"] = p != 0
        return node_t, bal, flags

    def faces(self, net, node_t, end):
        """Front and back temperature of every triangle for one solve: solved sides from their node, set-point sides from their body at the end, NaN on sides with no node."""
        return net.face_temperatures(np.where(np.isfinite(node_t), node_t, np.nan), self.t_bound[end])
