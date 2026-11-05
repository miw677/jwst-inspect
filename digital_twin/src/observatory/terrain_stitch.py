"""Join unequal terrain levels along the coarser measured mesh boundary."""

import numpy as np


def stitch_boundaries(tiles):
    result = {
        key: {name: np.array(value, copy=True) for name, value in data.items() if name in ("points_m", "normals", "ocean_points_m", "ocean_normals")}
        for key, data in tiles.items()
    }
    ordered = sorted(tiles, key=lambda key: key[0])
    links = []
    for fine in ordered:
        data = tiles[fine]
        west, south, east, north = data["bounds_deg"]
        size = round(np.sqrt(len(data["points_m"])))
        segments = size - 1
        for coarse in ordered:
            if coarse[0] >= fine[0]:
                break
            other = tiles[coarse]
            w, s, e, n = other["bounds_deg"]
            other_size = round(np.sqrt(len(other["points_m"])))
            relationships = []
            if min(north, n) > max(south, s):
                if (west - e) % 360 == 0:
                    relationships.append(("west", "east", np.linspace(south, north, size), s, n))
                if (east - w) % 360 == 0:
                    relationships.append(("east", "west", np.linspace(south, north, size), s, n))
            if min(east, e) > max(west, w):
                if south == n:
                    relationships.append(("south", "north", np.linspace(west, east, size), w, e))
                if north == s:
                    relationships.append(("north", "south", np.linspace(west, east, size), w, e))
            slices = {"west": (slice(None), 0), "east": (slice(None), -1), "south": (0, slice(None)), "north": (-1, slice(None))}
            for edge, other_edge, coordinates, low, high in relationships:
                chosen = np.flatnonzero((coordinates >= low) & (coordinates <= high))
                u = np.clip((coordinates[chosen] - low) / (high - low) * (other_size - 1), 0, other_size - 1)
                i = np.floor(u).astype(int)
                j = np.minimum(i + 1, other_size - 1)
                weight = (u - i)[:, None]
                for name in result[fine]:
                    source = result[coarse][name].reshape(other_size, other_size, 3)[slices[other_edge]]
                    values = (1 - weight) * source[i] + weight * source[j]
                    if name.endswith("points_m"):
                        values += other["center_m"] - data["center_m"]
                    else:
                        values /= np.linalg.norm(values, axis=1, keepdims=True)
                    target = result[fine][name].reshape(size, size, 3)[slices[edge]]
                    target[chosen] = values
                links.append({"fine": fine, "coarse": coarse, "edge": edge, "vertices": len(chosen)})
    return result, links
