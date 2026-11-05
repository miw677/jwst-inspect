"""Select source-limited terrain detail from camera geometry without a Kit dependency."""

import time

import numpy as np

from .common import knob
from .terrain_tiles import children, roots


class TerrainPlanner:
    def __init__(self, factory):
        self.factory = factory
        self.descriptors = {}

    def descriptor(self, body, key):
        token = (body, key)
        if token not in self.descriptors:
            self.descriptors[token] = self.factory.descriptor(body, key)
        return self.descriptors[token]

    def select(self, poses, focal, tangents, loaded=()):
        started = time.perf_counter()
        desired = set()
        requests = []
        limited = 0
        errors = []

        def visit(body, key):
            nonlocal limited
            desc = self.descriptor(body, key)
            eye, rotation = poses[body]
            center = np.asarray(desc["center_m"])
            radius = desc["bounding_radius_m"]
            delta = center - eye
            c = rotation.T @ delta
            forward = -c[2]
            distance = np.linalg.norm(delta)
            if (
                forward + radius <= 0
                or abs(c[0]) > max(forward, 0) * tangents[0] + radius * np.sqrt(1 + tangents[0] ** 2)
                or abs(c[1]) > max(forward, 0) * tangents[1] + radius * np.sqrt(1 + tangents[1] ** 2)
            ):
                return
            model = self.factory.models[body]
            flattening = 1 / model.inverse_flattening if model.inverse_flattening else 0.0
            minimum = model.elevation.manifest["minimum_source_units"] * model.elevation.factor
            if model.geoid:
                minimum += model.geoid.manifest["minimum_source_units"] * model.geoid.factor
            eye_distance = np.linalg.norm(eye)
            occluder = model.a * (1 - flattening) + min(0, minimum)
            if eye_distance > occluder and distance > radius:
                angle = np.arccos(np.clip(np.dot(delta, -eye) / (distance * eye_distance), -1, 1))
                if angle + np.arcsin(min(1, radius / distance)) < np.arcsin(occluder / eye_distance) and distance - radius > np.sqrt(
                    eye_distance**2 - occluder**2
                ):
                    return
            nearest = max(distance - radius, knob("OBS_TERRAIN_MIN_PROJECTION_DISTANCE_M", 1.0))
            error = desc["conservative_error_m"] * focal / nearest
            texel = self.factory.models[body].a * np.radians(desc["texture_spacing_deg"]) * focal / nearest
            tolerance = knob("OBS_TERRAIN_SCREEN_ERROR_PX", 2.0)
            native_spacing = min(self.factory.images[body].transform.a, -self.factory.images[body].transform.e)
            can_improve_texture = (desc["bounds_deg"][2] - desc["bounds_deg"][0]) / native_spacing > self.factory.texture_size
            refine = error > tolerance or (texel > tolerance and can_improve_texture)
            if refine and key[0] < desc["maximum_level"]:
                for child in children(key):
                    visit(body, child)
            else:
                desired.add((body, key))
                errors.append(error)
                if refine or (texel > tolerance and not can_improve_texture):
                    limited += 1
            if (body, key) not in loaded:
                requests.append((body, key))

        for body in poses:
            for key in roots():
                visit(body, key)
        requests.sort(key=lambda item: item[1][0])
        return {
            "desired": desired,
            "requests": requests,
            "source_resolution_limited": limited,
            "maximum_bound_px": max(errors, default=0.0),
            "selection_started": started,
            "poses": poses,
        }
