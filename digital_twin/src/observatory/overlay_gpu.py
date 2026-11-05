"""Current-camera double-precision CUDA projection and depth tests for viewport paths."""

import time

import numpy as np
import warp as wp


@wp.kernel
def camera_points(points: wp.array(dtype=wp.vec3d), curve_ids: wp.array(dtype=int), origins: wp.array(dtype=wp.vec3d), bases: wp.array(dtype=wp.mat33d), curve_ends: wp.array(dtype=int), endpoint_flags: wp.array(dtype=int), endpoints: wp.array(dtype=wp.vec3d), eye: wp.vec3d, rotation: wp.mat33d, camera: wp.array(dtype=wp.vec3d), nearest: wp.array(dtype=wp.float64)):
    i = wp.tid()
    curve = curve_ids[i]
    world = bases[curve] * points[i] + origins[curve]
    if i == curve_ends[curve] and endpoint_flags[curve] != 0:
        world = endpoints[curve]
    point = rotation * (world - eye)
    camera[i] = point
    wp.atomic_min(nearest, curve, wp.length(point))


@wp.kernel
def select_points(importance: wp.array(dtype=wp.float64), curve_ids: wp.array(dtype=int), nearest: wp.array(dtype=wp.float64), pixel_scale: wp.float64, near: wp.float64, chosen: wp.array(dtype=int)):
    i = wp.tid()
    chosen[i] = int(importance[i] >= wp.max(nearest[curve_ids[i]], near) * pixel_scale)


@wp.kernel
def compact_points(camera: wp.array(dtype=wp.vec3d), curve_ids: wp.array(dtype=int), chosen: wp.array(dtype=int), prefix: wp.array(dtype=int), compact: wp.array(dtype=wp.vec3d), compact_curves: wp.array(dtype=int)):
    i = wp.tid()
    if chosen[i] != 0:
        index = prefix[i] - 1
        compact[index] = camera[i]
        compact_curves[index] = curve_ids[i]


@wp.kernel
def clip_segments(camera: wp.array(dtype=wp.vec3d), curve_ids: wp.array(dtype=int), prefix: wp.array(dtype=int), tan_x: wp.float64, tan_y: wp.float64, near: wp.float64, output: wp.array(dtype=wp.vec3d), output_curve: wp.array(dtype=int)):
    i = wp.tid()
    output_curve[i] = -1
    if i + 1 < prefix[prefix.shape[0] - 1] and curve_ids[i] == curve_ids[i + 1]:
        a = camera[i]
        b = camera[i + 1]
        enter = wp.float64(0.0)
        leave = wp.float64(1.0)
        valid = wp.isfinite(a[0]) and wp.isfinite(a[1]) and wp.isfinite(a[2]) and wp.isfinite(b[0]) and wp.isfinite(b[1]) and wp.isfinite(b[2])
        for plane in range(5):
            da = -a[2] - near
            db = -b[2] - near
            if plane == 1:
                da = a[0] - a[2] * tan_x
                db = b[0] - b[2] * tan_x
            elif plane == 2:
                da = -a[0] - a[2] * tan_x
                db = -b[0] - b[2] * tan_x
            elif plane == 3:
                da = a[1] - a[2] * tan_y
                db = b[1] - b[2] * tan_y
            elif plane == 4:
                da = -a[1] - a[2] * tan_y
                db = -b[1] - b[2] * tan_y
            if da < wp.float64(0.0) and db < wp.float64(0.0):
                valid = False
            if da != db:
                cross = da / (da - db)
                if da < wp.float64(0.0):
                    enter = wp.max(enter, cross)
                if db < wp.float64(0.0):
                    leave = wp.min(leave, cross)
        if valid and enter <= leave:
            first = a + enter * (b - a)
            last = a + leave * (b - a)
            output[i * 2] = wp.vec3d(first[0] / (-first[2] * tan_x), first[1] / (-first[2] * tan_y), -first[2])
            output[i * 2 + 1] = wp.vec3d(last[0] / (-last[2] * tan_x), last[1] / (-last[2] * tan_y), -last[2])
            output_curve[i] = curve_ids[i]


@wp.kernel
def sample_counts(segments: wp.array(dtype=wp.vec3d), width: int, height: int, step_px: wp.float64, terminal: wp.array(dtype=int), counts: wp.array(dtype=int)):
    i = wp.tid()
    a = segments[2 * i]
    b = segments[2 * i + 1]
    delta = wp.vec2d((b[0] - a[0]) * wp.float64(width) / wp.float64(2.0), (b[1] - a[1]) * wp.float64(height) / wp.float64(2.0))
    counts[i] = wp.max(1, int(wp.ceil(wp.length(delta) / step_px))) + terminal[i]


@wp.kernel
def sample_visibility(segments: wp.array(dtype=wp.vec3d), prefix: wp.array(dtype=int), terminal: wp.array(dtype=int), depth: wp.array2d(dtype=wp.float32), tolerance: wp.float64, floor_m: wp.float64, hidden: wp.array(dtype=int), locations: wp.array(dtype=wp.vec2d)):
    i = wp.tid()
    # int() declares a mutable loop variable inside a Warp kernel; a bare literal is a constant the loop may not reassign
    low = int(0)  # noqa: UP018
    high = prefix.shape[0] - 1
    while low < high:
        middle = (low + high) // 2
        if prefix[middle] <= i:
            low = middle + 1
        else:
            high = middle
    segment = low
    # int() declares a mutable loop variable inside a Warp kernel; a bare literal is a constant the loop may not reassign
    start = int(0)  # noqa: UP018
    if segment > 0:
        start = prefix[segment - 1]
    count = prefix[segment] - start - terminal[segment]
    fraction = wp.float64(i - start) / wp.float64(count)
    a = segments[segment * 2]
    b = segments[segment * 2 + 1]
    xy = wp.vec2d(a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction)
    projected_depth = wp.float64(1.0) / (wp.float64(1.0) / a[2] + (wp.float64(1.0) / b[2] - wp.float64(1.0) / a[2]) * fraction)
    column = wp.clamp(int(wp.floor((xy[0] + wp.float64(1.0)) * wp.float64(depth.shape[1]) / wp.float64(2.0))), 0, depth.shape[1] - 1)
    row = wp.clamp(int(wp.floor((wp.float64(1.0) - xy[1]) * wp.float64(depth.shape[0]) / wp.float64(2.0))), 0, depth.shape[0] - 1)
    rendered = wp.float64(depth[row, column])
    hidden[i] = int(wp.isfinite(rendered) and rendered > wp.float64(0.0) and projected_depth > rendered * (wp.float64(1.0) + tolerance) + floor_m)
    locations[i] = xy


@wp.kernel
def style_lengths(segments: wp.array(dtype=wp.vec3d), canvas: wp.vec2d, lengths: wp.array(dtype=wp.float64)):
    i = wp.tid()
    a = segments[i * 2]
    b = segments[i * 2 + 1]
    lengths[i] = wp.length(wp.vec2d((b[0] - a[0]) * canvas[0] / wp.float64(2.0), (b[1] - a[1]) * canvas[1] / wp.float64(2.0)))


@wp.kernel
def style_counts(lengths: wp.array(dtype=wp.float64), length_prefix: wp.array(dtype=wp.float64), chain_starts: wp.array(dtype=int), dashes: wp.array(dtype=wp.float64), gap: wp.float64, counts: wp.array(dtype=int)):
    i = wp.tid()
    counts[i] = 0
    if lengths[i] > wp.float64(0.0):
        counts[i] = 1
        if dashes[i] > wp.float64(0.0):
            start = wp.float64(0.0)
            if i > 0:
                start = length_prefix[i - 1]
            if chain_starts[i] > 0:
                start -= length_prefix[chain_starts[i] - 1]
            period = dashes[i] + gap
            counts[i] = int(wp.floor((start + lengths[i]) / period)) - int(wp.floor(start / period)) + 1


@wp.kernel
def style_world_lines(segments: wp.array(dtype=wp.vec3d), lengths: wp.array(dtype=wp.float64), length_prefix: wp.array(dtype=wp.float64), chain_starts: wp.array(dtype=int), dashes: wp.array(dtype=wp.float64), gap: wp.float64, prefix: wp.array(dtype=int), tan_x: wp.float64, tan_y: wp.float64, camera_stage: wp.mat33d, eye_stage: wp.vec3d, units: wp.float64, world: wp.array(dtype=wp.vec3f), owner: wp.array(dtype=int)):
    i = wp.tid()
    # int() declares a mutable loop variable inside a Warp kernel; a bare literal is a constant the loop may not reassign
    low = int(0)  # noqa: UP018
    high = prefix.shape[0] - 1
    while low < high:
        middle = (low + high) // 2
        if prefix[middle] <= i:
            low = middle + 1
        else:
            high = middle
    segment = low
    # int() declares a mutable loop variable inside a Warp kernel; a bare literal is a constant the loop may not reassign
    count_start = int(0)  # noqa: UP018
    if segment > 0:
        count_start = prefix[segment - 1]
    first = wp.float64(0.0)
    last = wp.float64(1.0)
    if dashes[segment] > wp.float64(0.0):
        start = wp.float64(0.0)
        if segment > 0:
            start = length_prefix[segment - 1]
        if chain_starts[segment] > 0:
            start -= length_prefix[chain_starts[segment] - 1]
        period = dashes[segment] + gap
        cycle = wp.floor(start / period) + wp.float64(i - count_start)
        on = wp.max(start, cycle * period)
        off = wp.min(start + lengths[segment], cycle * period + dashes[segment])
        first = (on - start) / lengths[segment]
        last = (off - start) / lengths[segment]
    owner[i] = -1
    if last > first:
        owner[i] = segment
        a = segments[segment * 2]
        b = segments[segment * 2 + 1]
        for endpoint in range(2):
            fraction = first
            if endpoint == 1:
                fraction = last
            z = wp.float64(1.0) / (wp.float64(1.0) / a[2] + (wp.float64(1.0) / b[2] - wp.float64(1.0) / a[2]) * fraction)
            x = a[0] + (b[0] - a[0]) * fraction
            y = a[1] + (b[1] - a[1]) * fraction
            position = camera_stage * (wp.vec3d(x * tan_x * z, y * tan_y * z, -z) / units) + eye_stage
            world[i * 2 + endpoint] = wp.vec3f(wp.float32(position[0]), wp.float32(position[1]), wp.float32(position[2]))


class OverlayProjection:
    """Keep curve geometry resident and return current-view UI vertices on one CUDA stream."""

    def __init__(self, device):
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError(f"overlay projection requires the allocated CUDA device, detected={self.device}")
        self.stream = wp.Stream(self.device)
        self.records = []
        self.count = 0
        self.depth_identity = None
        self.depth = None
        self.host_buffers = {}
        self.metrics = {"backend": "warp_cuda", "device": str(self.device), "geometry_uploads": 0, "projection_frames": 0}

    def download(self, *arrays):
        """Copy only this stream's results into retained pinned host buffers."""
        buffers = []
        for index, array in enumerate(arrays):
            key = (index, array.dtype)
            target = self.host_buffers.get(key)
            if target is None or target.shape != array.shape:
                target = wp.empty(array.shape, dtype=array.dtype, device="cpu", pinned=True)
                self.host_buffers[key] = target
            wp.copy(target, array, stream=self.stream)
            buffers.append(target)
        wp.synchronize_stream(self.stream)
        return [buffer.numpy() for buffer in buffers]

    def set_geometry(self, records):
        started = time.perf_counter()
        self.records = records
        self.host_buffers.clear()
        lengths = [len(record[0]) for record in records]
        self.count = sum(lengths)
        with wp.ScopedStream(self.stream):
            if self.count:
                points = np.concatenate([record[0] for record in records])
                importance = []
                for record in records:
                    values = np.array(record[5], dtype=np.float64, copy=True) if record[5] is not None else np.full(len(record[0]), np.inf)
                    if len(values):
                        values[0] = values[-1] = np.inf
                    importance.append(values)
                self.points = wp.array(points, dtype=wp.vec3d, device=self.device)
                self.importance = wp.array(np.concatenate(importance), dtype=wp.float64, device=self.device)
                self.curve_ends = wp.array(np.cumsum(lengths, dtype=np.int32) - 1, dtype=int, device=self.device)
                self.curve_ids = wp.array(np.repeat(np.arange(len(records), dtype=np.int32), lengths), dtype=int, device=self.device)
                self.camera = wp.empty(self.count, dtype=wp.vec3d, device=self.device)
                self.compact = wp.empty(self.count, dtype=wp.vec3d, device=self.device)
                self.compact_curves = wp.empty(self.count, dtype=int, device=self.device)
                self.chosen = wp.empty(self.count, dtype=int, device=self.device)
                self.prefix = wp.empty(self.count, dtype=int, device=self.device)
                self.nearest = wp.empty(len(records), dtype=wp.float64, device=self.device)
                self.projected = wp.empty(self.count * 2, dtype=wp.vec3d, device=self.device)
                self.projected_curves = wp.empty(self.count, dtype=int, device=self.device)
        self.metrics.update(geometry_uploads=self.metrics["geometry_uploads"] + 1, source_points=self.count, geometry_upload_s=time.perf_counter() - started)

    def project(self, eye, rotation, fov, aspect, near, pixel_scale, transforms, endpoints=None):
        started = time.perf_counter()
        if not self.count:
            return [np.empty((0, 2, 3)) for _ in self.records]
        origins, bases = zip(*(transforms[record[4]] for record in self.records), strict=True)
        endpoints = endpoints or {}
        endpoint_flags = np.array([int(i in endpoints) for i in range(len(self.records))], dtype=np.int32)
        endpoint_positions = np.array([endpoints.get(i, np.zeros(3)) for i in range(len(self.records))], dtype=np.float64)
        with wp.ScopedStream(self.stream):
            self.nearest.fill_(float("inf"))
            origins_gpu = wp.array(np.asarray(origins), dtype=wp.vec3d, device=self.device)
            bases_gpu = wp.array(np.asarray(bases), dtype=wp.mat33d, device=self.device)
            endpoint_flags_gpu = wp.array(endpoint_flags, dtype=int, device=self.device)
            endpoint_positions_gpu = wp.array(endpoint_positions, dtype=wp.vec3d, device=self.device)
            wp.launch(camera_points, self.count, inputs=[self.points, self.curve_ids, origins_gpu, bases_gpu, self.curve_ends, endpoint_flags_gpu, endpoint_positions_gpu, wp.vec3d(*eye), wp.mat33d(np.asarray(rotation).T.ravel().tolist()), self.camera, self.nearest], device=self.device)
            wp.launch(select_points, self.count, inputs=[self.importance, self.curve_ids, self.nearest, wp.float64(pixel_scale), wp.float64(near), self.chosen], device=self.device)
            wp.utils.array_scan(self.chosen, self.prefix)
            wp.launch(compact_points, self.count, inputs=[self.camera, self.curve_ids, self.chosen, self.prefix, self.compact, self.compact_curves], device=self.device)
            tan = float(np.tan(fov / 2))
            wp.launch(clip_segments, self.count, inputs=[self.compact, self.compact_curves, self.prefix, wp.float64(tan * aspect), wp.float64(tan), wp.float64(near), self.projected, self.projected_curves], device=self.device)
            ids, points = self.download(self.projected_curves, self.projected)
            points = points.reshape(-1, 2, 3)
        self.metrics.update(projection_frames=self.metrics["projection_frames"] + 1, projection_s=time.perf_counter() - started, visible_segments=int(np.count_nonzero(ids >= 0)))
        return [points[ids == index] for index in range(len(self.records))]

    def native_lines(self, chains, owners, view, frame_origin, frame_basis, units):
        """Cut pixel dashes on CUDA and recover depth-preserving native world-line endpoints."""
        started = time.perf_counter()
        if not chains:
            return ([], [], [], [])
        counts = np.asarray([len(chain) - 1 for chain in chains], dtype=np.int32)
        segments = np.concatenate([np.stack((chain[:-1], chain[1:]), axis=1) for chain in chains])
        if not len(segments):
            return ([], [], [], [])
        k = view["knobs"]
        dash_map = {"design": k["OBS_ORBIT_DESIGN_DOT_PX"], "reference_future": k["OBS_ORBIT_FUTURE_DASH_PX"]}
        dashes = np.repeat([dash_map.get(record[2], 0.0) for record in owners], counts)
        chain_starts = np.repeat(np.r_[0, np.cumsum(counts)[:-1]], counts).astype(np.int32)
        with wp.ScopedStream(self.stream):
            device_segments = wp.array(segments.reshape(-1, 3), dtype=wp.vec3d, device=self.device)
            device_starts = wp.array(chain_starts, dtype=int, device=self.device)
            device_dashes = wp.array(dashes, dtype=wp.float64, device=self.device)
            lengths = wp.empty(len(segments), dtype=wp.float64, device=self.device)
            length_prefix = wp.empty(len(segments), dtype=wp.float64, device=self.device)
            style_count = wp.empty(len(segments), dtype=int, device=self.device)
            prefix = wp.empty(len(segments), dtype=int, device=self.device)
            wp.launch(style_lengths, len(segments), inputs=[device_segments, wp.vec2d(*view["canvas"]), lengths], device=self.device)
            wp.utils.array_scan(lengths, length_prefix)
            wp.launch(style_counts, len(segments), inputs=[lengths, length_prefix, device_starts, device_dashes, wp.float64(k["OBS_ORBIT_DASH_GAP_PX"]), style_count], device=self.device)
            wp.utils.array_scan(style_count, prefix)
            total = int(self.download(prefix)[0][-1])
            if not total:
                return ([], [], [], [])
            output = wp.empty(total * 2, dtype=wp.vec3f, device=self.device)
            output_owner = wp.empty(total, dtype=int, device=self.device)
            tan = float(np.tan(view["fov"] / 2))
            camera_stage = np.asarray(frame_basis).T @ view["rotation"]
            eye_stage = (view["eye"] - frame_origin) @ frame_basis / units
            wp.launch(style_world_lines, total, inputs=[device_segments, lengths, length_prefix, device_starts, device_dashes, wp.float64(k["OBS_ORBIT_DASH_GAP_PX"]), prefix, wp.float64(tan * view["aspect"]), wp.float64(tan), wp.mat33d(camera_stage.ravel().tolist()), wp.vec3d(*eye_stage), wp.float64(units), output, output_owner], device=self.device)
            world, indices = self.download(output, output_owner)
        valid = indices >= 0
        world = world.reshape(-1, 2, 3)[valid]
        segment_chains = np.repeat(np.arange(len(chains)), counts)
        line_owners = [owners[index] for index in segment_chains[indices[valid]]]
        colors = [tuple(((int(record[1]) >> shift) & 255) / 255.0 for shift in (0, 8, 16, 24)) for record in line_owners]
        widths = [float(k["OBS_ACTIVE_ORBIT_WIDTH_PX"] if record[2] == "active" else k["OBS_ORBIT_WIDTH_PX"]) for record in line_owners]
        self.metrics.update(native_style_s=time.perf_counter() - started, native_segments=len(world))
        return (world[:, 0].tolist(), world[:, 1].tolist(), colors, widths)

    def occlude(self, chains, depth, step_px, tolerance, floor_m):
        started = time.perf_counter()
        if not chains:
            return []
        counts = [len(chain) - 1 for chain in chains]
        segments = np.concatenate([np.stack((chain[:-1], chain[1:]), axis=1) for chain in chains])
        if not len(segments):
            return [[] for _ in chains]
        with wp.ScopedStream(self.stream):
            identity = depth["identity"]
            if self.depth_identity != identity:
                self.depth = wp.array(depth["image"], dtype=wp.float32, device=self.device)
                self.depth_identity = identity
            device_segments = wp.array(segments.reshape(-1, 3), dtype=wp.vec3d, device=self.device)
            terminal = np.zeros(len(segments), dtype=np.int32)
            terminal[np.cumsum(counts) - 1] = 1
            device_terminal = wp.array(terminal, dtype=int, device=self.device)
            device_counts = wp.empty(len(segments), dtype=int, device=self.device)
            prefix = wp.empty(len(segments), dtype=int, device=self.device)
            wp.launch(sample_counts, len(segments), inputs=[device_segments, self.depth.shape[1], self.depth.shape[0], wp.float64(step_px), device_terminal, device_counts], device=self.device)
            wp.utils.array_scan(device_counts, prefix)
            offsets = self.download(prefix)[0].copy()
            samples = int(offsets[-1])
            hidden = wp.empty(samples, dtype=int, device=self.device)
            locations = wp.empty(samples, dtype=wp.vec2d, device=self.device)
            wp.launch(sample_visibility, samples, inputs=[device_segments, prefix, device_terminal, self.depth, wp.float64(tolerance), wp.float64(floor_m), hidden, locations], device=self.device)
            hidden_host, locations_host = self.download(hidden, locations)
            hidden_host = hidden_host.astype(bool)
        results = []
        segment_start = 0
        for chain, count in zip(chains, counts, strict=True):
            segment_end = segment_start + count
            first = int(offsets[segment_start - 1]) if segment_start else 0
            last = int(offsets[segment_end - 1]) - 1
            mask = hidden_host[first : last + 1]
            if not mask.any():
                results.append([chain[:, :2]])
            elif mask.all():
                results.append([])
            else:
                transitions = np.flatnonzero(mask[:-1] != mask[1:])
                starts = np.r_[0, transitions + 1]
                ends = np.r_[transitions, len(mask) - 1]
                vertex_samples = np.r_[first, offsets[segment_start:segment_end - 1], last] - first
                pieces = []
                for start, end in zip(starts, ends, strict=True):
                    if mask[start]:
                        continue
                    vertices = []
                    if start:
                        vertices.append((locations_host[first + start - 1] + locations_host[first + start]) / 2)
                    vertices.extend(chain[(vertex_samples >= start) & (vertex_samples <= end), :2])
                    if end < len(mask) - 1:
                        vertices.append((locations_host[first + end] + locations_host[first + end + 1]) / 2)
                    if len(vertices) >= 2:
                        pieces.append(np.asarray(vertices))
                results.append(pieces)
            segment_start = segment_end
        self.metrics.update(occlusion_s=time.perf_counter() - started, depth_samples=samples)
        return results
