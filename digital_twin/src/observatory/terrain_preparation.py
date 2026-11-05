"""Prepare GPU terrain arrays without holding the native frame callback."""

import time
from pathlib import Path

import numpy as np


def cuda_backend():
    """Use the device exposed by the enclosing native allocation."""
    import cupy as cp

    if cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("terrain preparation requires the native allocation's single visible CUDA device")
    return cp


def prepare_geometry(manifest, units):
    """Decompress retained source bytes and prepare USD arrays on a worker CUDA stream."""
    started = time.perf_counter()
    with np.load(Path(manifest["directory"]) / "geometry.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    decompressed = time.perf_counter()
    cp = cuda_backend()
    with cp.cuda.Stream(non_blocking=True):
        prepared = {}
        for name in ("points_m", "ocean_points_m", "normals", "ocean_normals"):
            if name in data:
                array = cp.asarray(data[name])
                prepared[name] = cp.asnumpy((array / units if name.endswith("points_m") else array).astype(cp.float32))
        prepared["indices"] = cp.asnumpy(cp.asarray(data["indices"], dtype=cp.int32))
        prepared["counts"] = cp.asnumpy(cp.full(len(data["indices"]) // 4, 4, dtype=cp.int32))
        prepared["uv"] = cp.asnumpy(cp.asarray(data["uv"], dtype=cp.float32))
        vertical = cp.asarray(data["points_m"], dtype=cp.float64) + cp.asarray(data["center_m"], dtype=cp.float64)
        prepared["vertical"] = cp.asnumpy((vertical / cp.linalg.norm(vertical, axis=-1, keepdims=True)).astype(cp.float32))
    data["_usd_arrays"] = prepared
    return data, {"decompress_s": decompressed - started, "gpu_prepare_s": time.perf_counter() - decompressed, "prepare_s": time.perf_counter() - started}


def prepare_boundaries(tiles_by_body, previous, units):
    """Stitch complete tile boundaries on CUDA and return only changed host attributes."""
    started = time.perf_counter()
    cp = cuda_backend()
    links = []
    changes = []
    committed = {}
    with cp.cuda.Stream(non_blocking=True):
        for body, tiles in tiles_by_body.items():
            result = {
                key: {name: cp.asarray(value).copy() for name, value in data.items() if name in ("points_m", "normals", "ocean_points_m", "ocean_normals")}
                for key, data in tiles.items()
            }
            ordered = sorted(tiles, key=lambda key: key[0])
            for fine in ordered:
                data = tiles[fine]
                west, south, east, north = data["bounds_deg"]
                size = round(len(data["points_m"]) ** 0.5)
                for coarse in ordered:
                    if coarse[0] >= fine[0]:
                        break
                    other = tiles[coarse]
                    w, s, e, n = other["bounds_deg"]
                    other_size = round(len(other["points_m"]) ** 0.5)
                    relationships = []
                    if min(north, n) > max(south, s):
                        if (west - e) % 360 == 0:
                            relationships.append(("west", "east", cp.linspace(south, north, size), s, n))
                        if (east - w) % 360 == 0:
                            relationships.append(("east", "west", cp.linspace(south, north, size), s, n))
                    if min(east, e) > max(west, w):
                        if south == n:
                            relationships.append(("south", "north", cp.linspace(west, east, size), w, e))
                        if north == s:
                            relationships.append(("north", "south", cp.linspace(west, east, size), w, e))
                    slices = {"west": (slice(None), 0), "east": (slice(None), -1), "south": (0, slice(None)), "north": (-1, slice(None))}
                    for edge, other_edge, coordinates, low, high in relationships:
                        chosen = cp.flatnonzero((coordinates >= low) & (coordinates <= high))
                        u = cp.clip((coordinates[chosen] - low) / (high - low) * (other_size - 1), 0, other_size - 1)
                        i = cp.floor(u).astype(cp.int64)
                        j = cp.minimum(i + 1, other_size - 1)
                        weight = (u - i)[:, None]
                        for name in result[fine]:
                            source = result[coarse][name].reshape(other_size, other_size, 3)[slices[other_edge]]
                            values = (1 - weight) * source[i] + weight * source[j]
                            if name.endswith("points_m"):
                                values += cp.asarray(other["center_m"]) - cp.asarray(data["center_m"])
                            else:
                                values /= cp.linalg.norm(values, axis=1, keepdims=True)
                            result[fine][name].reshape(size, size, 3)[slices[edge]][chosen] = values
                        links.append({"body": body, "fine": fine, "coarse": coarse, "edge": edge, "vertices": int(chosen.size)})
            for key, data in result.items():
                token = (body, key)
                committed[token] = {}
                for surface, point, normal in (("Surface", "points_m", "normals"), ("Ocean", "ocean_points_m", "ocean_normals")):
                    if point not in data:
                        continue
                    points = (data[point] / units).astype(cp.float32)
                    normals = data[normal].astype(cp.float32)
                    old = previous[token]
                    points_changed = not bool(cp.array_equal(cp.asarray(old[point]), points))
                    normals_changed = not bool(cp.array_equal(cp.asarray(old[normal]), normals))
                    if points_changed or normals_changed:
                        host_points, host_normals = cp.asnumpy(points), cp.asnumpy(normals)
                        changes.append((token, surface, host_points, host_normals, points_changed, normals_changed))
                    else:
                        host_points, host_normals = old[point], old[normal]
                    committed[token][point] = host_points
                    committed[token][normal] = host_normals
    return {"changes": changes, "committed": committed, "boundaries": links, "prepare_s": time.perf_counter() - started}
