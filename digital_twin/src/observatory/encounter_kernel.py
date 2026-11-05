"""Compiled 0.01 s integration of the proximity encounter between control updates: the same step formulas as Encounter.advance, returning to Python at every control boundary and on every rare event."""

import math

import numpy as np
from numba import njit

from .pulse_coherence import modulate as _modulate

modulate = njit(cache=True)(_modulate)

# segment outcomes
DONE = 0
CONTROL = 1
FALLBACK = 2

PHASE_CODES = {"approach": 0, "survey": 1, "retreat": 2}


@njit(cache=True)
def cross3(a, b):
    out = np.empty(3)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out


@njit(cache=True)
def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def norm3(a):
    return math.sqrt(dot3(a, a))


@njit(cache=True)
def matvec(m, v):
    out = np.empty(3)
    for i in range(3):
        out[i] = m[i, 0] * v[0] + m[i, 1] * v[1] + m[i, 2] * v[2]
    return out


@njit(cache=True)
def tmatvec(m, v):
    out = np.empty(3)
    for i in range(3):
        out[i] = m[0, i] * v[0] + m[1, i] * v[1] + m[2, i] * v[2]
    return out


@njit(cache=True)
def matmul3(a, b):
    out = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            out[i, j] = a[i, 0] * b[0, j] + a[i, 1] * b[1, j] + a[i, 2] * b[2, j]
    return out


@njit(cache=True)
def rotvec_matrix(v):
    """scipy Rotation.from_rotvec(v).as_matrix(): quaternion with the small-angle series, then the quaternion matrix."""
    angle = norm3(v)
    if angle <= 1e-3:
        angle2 = angle * angle
        scale = 0.5 - angle2 / 48 + angle2 * angle2 / 3840
    else:
        scale = math.sin(angle / 2) / angle
    x, y, z, w = scale * v[0], scale * v[1], scale * v[2], math.cos(angle / 2)
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    out = np.empty((3, 3))
    out[0, 0] = x2 - y2 - z2 + w2
    out[1, 0] = 2 * (xy + zw)
    out[2, 0] = 2 * (xz - yw)
    out[0, 1] = 2 * (xy - zw)
    out[1, 1] = -x2 + y2 - z2 + w2
    out[2, 1] = 2 * (yz + xw)
    out[0, 2] = 2 * (xz + yw)
    out[1, 2] = 2 * (yz - xw)
    out[2, 2] = -x2 - y2 + z2 + w2
    return out


@njit(cache=True)
def shadow_fraction(position, sun, occulter, sun_radius, occulter_radius):
    s = sun - position
    b = occulter - position
    ds, db = norm3(s), norm3(b)
    if db >= ds or db <= occulter_radius:
        return 0.0 if db <= occulter_radius else 1.0
    a = math.asin(min(1.0, sun_radius / ds))
    c = math.asin(min(1.0, occulter_radius / db))
    d = math.acos(min(1.0, max(-1.0, dot3(s, b) / (ds * db))))
    if d >= a + c:
        return 1.0
    if d <= abs(a - c):
        return max(0.0, 1 - (c / a) ** 2) if a > c else 0.0
    x = (d * d + a * a - c * c) / (2 * d * a)
    y = (d * d + c * c - a * a) / (2 * d * c)
    overlap = (
        a * a * math.acos(min(1.0, max(-1.0, x)))
        + c * c * math.acos(min(1.0, max(-1.0, y)))
        - 0.5 * math.sqrt(max(0.0, (-d + a + c) * (d + a - c) * (d - a + c) * (d + a + c)))
    )
    return 1 - overlap / (math.pi * a * a)


@njit(cache=True)
def differential_gravity(relative, target_position, positions, gm):
    total = np.zeros(3)
    for i in range(positions.shape[0]):
        d = positions[i] - target_position
        squared = dot3(d, d)
        if squared == 0:
            return total, False
        q = dot3(relative, relative - 2 * d) / squared
        if q <= -1:
            return total, False
        factor = gm[i] / squared**1.5
        scale = math.expm1(-1.5 * math.log1p(q))
        for k in range(3):
            total[k] += factor * (scale * (d[k] - relative[k]) - relative[k])
    return total, True


@njit(cache=True)
def legendre(degree, sine, cosine, a, b):
    """Fully normalized associated Legendre functions and their latitude derivatives, the recursion harmonics.py uses."""
    p = np.zeros((degree + 1, degree + 1))
    dp = np.zeros((degree + 1, degree + 1))
    p[0, 0] = 1.0
    root3 = math.sqrt(3.0)
    p[1, 0] = root3 * sine
    p[1, 1] = root3 * cosine
    dp[1, 0] = root3 * cosine
    dp[1, 1] = root3 * -sine
    for n in range(2, degree + 1):
        f = math.sqrt((2 * n + 1) / (2 * n))
        p[n, n] = f * cosine * p[n - 1, n - 1]
        dp[n, n] = f * (-sine * p[n - 1, n - 1] + cosine * dp[n - 1, n - 1])
        g = math.sqrt(2 * n + 1)
        p[n, n - 1] = g * sine * p[n - 1, n - 1]
        dp[n, n - 1] = g * (cosine * p[n - 1, n - 1] + sine * dp[n - 1, n - 1])
        for m in range(n - 1):
            p[n, m] = a[n, m] * sine * p[n - 1, m] - b[n, m] * p[n - 2, m]
            dp[n, m] = a[n, m] * (cosine * p[n - 1, m] + sine * dp[n - 1, m]) - b[n, m] * dp[n - 2, m]
    return p, dp


@njit(cache=True)
def harmonic_acceleration(position, degree, c, s, a, b, gm, radius, pole_cosine):
    """EarthHarmonics.acceleration; returns ok False at the pole, where Python differentiates the potential instead."""
    r = norm3(position)
    horizontal = math.hypot(position[0], position[1])
    latitude = math.atan2(position[2], horizontal)
    longitude = math.atan2(position[1], position[0])
    out = np.zeros(3)
    cosine = math.cos(latitude)
    if horizontal / r < pole_cosine or abs(cosine) < pole_cosine:
        return out, False
    p, dp = legendre(degree, position[2] / r, horizontal / r, a, b)
    sine = math.sin(latitude)
    ar = 0.0
    at = 0.0
    ap = 0.0
    for n in range(degree + 1):
        radial = (radius / r) ** n
        for m in range(degree + 1):
            cm = math.cos(m * longitude)
            sm = math.sin(m * longitude)
            angular = c[n, m] * cm + s[n, m] * sm
            ar += (n + 1) * radial * p[n, m] * angular
            at += radial * dp[n, m] * angular
            ap += radial * p[n, m] * m * (-c[n, m] * sm + s[n, m] * cm)
    ar *= -gm / r**2
    at *= -gm / r**2
    ap *= gm / r**2 / cosine
    cl, sl = math.cos(longitude), math.sin(longitude)
    er = np.array([cosine * cl, cosine * sl, sine])
    et = np.array([sine * cl, sine * sl, -cosine])
    ep = np.array([-sl, cl, 0.0])
    for k in range(3):
        out[k] = ar * er[k] + at * et[k] + ap * ep[k]
    return out, True


@njit(cache=True)
def rigid_body(fuel, dry_mass, dry_center, dry_inertia, store_levels, store_centers, store_dimensions):
    """veritas_mass.rigid_body_from_dry with the cold gas at fuel first and every other store at its carried level."""
    count = store_levels.shape[0] + 1
    masses = np.empty(count)
    centers = np.empty((count, 3))
    masses[0] = dry_mass
    centers[0] = dry_center
    tensor = dry_inertia.copy()
    for i in range(1, count):
        amount = fuel if i == 1 else store_levels[i - 1]
        masses[i] = amount
        centers[i] = store_centers[i - 1]
        sides = store_dimensions[i - 1]
        ss = dot3(sides, sides)
        for k in range(3):
            tensor[k, k] += amount * (ss - sides[k] * sides[k]) / 12
    mass = 0.0
    for i in range(count):
        mass += masses[i]
    center = np.zeros(3)
    for i in range(count):
        center += masses[i] * centers[i]
    center = center / mass
    for i in range(count):
        delta = centers[i] - center
        dd = dot3(delta, delta)
        for j in range(3):
            for k in range(3):
                tensor[j, k] += masses[i] * ((dd if j == k else 0.0) - delta[j] * delta[k])
    return mass, center, tensor


@njit(cache=True)
def plume_mask(relative, rotation, omega, velocity, com, center, nozzle_positions, exhaust_directions, target_radius, cone, horizon):
    count = nozzle_positions.shape[0]
    mask = np.empty(count, dtype=np.bool_)
    motion = norm3(omega)
    speed = norm3(velocity)
    for i in range(count):
        position = relative + matvec(rotation, nozzle_positions[i] - com)
        toward = center - position
        distance = norm3(toward)
        exhaust = matvec(rotation, exhaust_directions[i])
        apparent = math.asin(min(1.0, target_radius / distance))
        margin = (motion + speed / distance) * horizon
        mask[i] = dot3(exhaust, toward / distance) < math.cos(min(math.pi, cone + apparent + margin))
    return mask


@njit(cache=True)
def safety(relative, velocity, omega, rotation, center, target_position, sun_position, mass_kg, inspector_radius, energy, fuel, q):
    """Encounter.safety without its actions: the result fields and one flag when any abort, failure or collision condition holds."""
    d = relative - center
    distance = norm3(d)
    clearance = distance - q[0] - inspector_radius
    if distance == 0:
        return np.zeros(9), True
    closing = max(0.0, -dot3(d, velocity) / distance)
    accel = q[1] / mass_kg * q[2]
    margin = q[3] + closing * (q[4] + q[5] + q[6] + q[7]) + closing**2 / (2 * accel)
    speed = norm3(velocity)
    required = q[8] + margin
    event = clearance <= 0 or clearance < required or speed > q[9] or norm3(omega) > q[10] or energy < q[11] * 3600 * q[12] or fuel <= 0 or energy <= 0
    toward_sun = sun_position - target_position - relative
    toward_sun = toward_sun / norm3(toward_sun)
    boresight = rotation[:, 1].copy()
    elongation = math.degrees(math.acos(min(1.0, max(-1.0, dot3(boresight, toward_sun)))))
    target_angle = math.acos(min(1.0, max(-1.0, dot3(boresight, -d / distance))))
    out = np.empty(9)
    out[0] = clearance
    out[1] = closing
    out[2] = margin
    out[3] = required
    out[4] = speed
    out[5] = elongation
    out[6] = 1.0 if elongation >= q[13] else 0.0
    out[7] = 1.0 if target_angle <= q[14] else 0.0
    out[8] = 1.0 if (out[6] > 0 and out[7] > 0) else 0.0
    return out, event


@njit(cache=True)
def segment(
    start,
    steps,
    h,
    left_et,
    skip_presafety,
    states,
    target_rotations,
    earth_rotations,
    non_gravity,
    body_gm,
    sun_index,
    sun_radius,
    body_radius,
    has_earth,
    harmonics_c,
    harmonics_s,
    harmonics_a,
    harmonics_b,
    harmonics_degree,
    harmonics_gm,
    harmonics_radius,
    pole_cosine,
    relative,
    velocity,
    rotation,
    omega,
    scalars,
    duty,
    credit,
    remaining_on,
    pending_et,
    pending_duty,
    pending_head,
    pending_count,
    pending_torque,
    duty_torque,
    wrench_error,
    mass_center,
    mass_inertia,
    target_delta_v,
    survey,
    corners,
    target_center,
    nozzle_positions,
    nozzle_directions,
    exhaust_directions,
    dry_mass,
    dry_center,
    dry_inertia,
    store_levels,
    store_centers,
    store_dimensions,
    q,
    fault,
    out_state,
    out_safety,
    out_forces,
    out_on,
    out_enabled,
):
    """Integrate steps start..steps-1 in place; stops at a control boundary (CONTROL, presafety done) or any rare event (FALLBACK)."""
    # scalars: 0 et, 1 step_id, 2 fuel, 3 energy, 4 next_control, 5 mass_kg, 6 fuel_rate, 7 min_clearance, 8 max_speed, 9 min_swept, 10 phase, 11 mass_changed
    # q: 0 target_radius, 1 nominal_thrust, 2 braking_fraction, 3 position_margin, 4 command_delay, 5 control_period, 6 max_interval, 7 recovery,
    #    8 min_surface_clearance, 9 max_relative_speed, 10 max_angular_rate, 11 battery_wh, 12 battery_abort_fraction, 13 sun_exclusion_deg, 14 half_fov,
    #    15 exhaust_speed, 16 min_on_time, 17 cone, 18 horizon, 19 avionics_w, 20 valve_w, 21 srp_reflectivity, 22 cell_efficiency, 23 wing_area,
    #    24 wing_count, 25 rear_area, 26 rear_count, 27 drive_limit, 28 solar_irradiance, 29 au, 30 light_speed, 31 area_x, 32 area_y, 33 area_z,
    #    34 pressure_x, 35 pressure_y, 36 pressure_z, 37 survey_angle, 38 survey_speed, 39 survey_surface_clearance, 40 arrival_tolerance, 41 target_origin_radius,
    #    42 wrench modulator error cap in single pulses, 43 wrench modulator torque weight
    # duty_torque: the body torque the applied duty was allocated for while a track held the attitude, NaN outside a track, when pulses follow the per-thruster credit
    # wrench_error: the commanded wrench impulse not yet delivered while a track holds the attitude
    # survey: 0 angle, 1 previous_angle, 2 actual_angle, 3..5 radial, 6..8 tangent
    # fault: 0 start_et, 1 end_et, 2 extra load watts, 3.. one thrust scale per nozzle, then body force N and body torque N m; start equal to end is no fault
    count = nozzle_positions.shape[0]
    bodies = body_gm.shape[0]
    pressure_center = np.array([q[34], q[35], q[36]])
    for index in range(start, steps):
        target = states[index, 0]
        target_position = target[:3].copy()
        positions = states[index, 1 : bodies + 1, :3].copy()
        sun_position = positions[sun_index].copy()
        com = mass_center.copy()
        inspector_radius = 0.0
        for c in range(corners.shape[0]):
            inspector_radius = max(inspector_radius, norm3(corners[c] - com))
        center = matvec(target_rotations[index], target_center)
        if not (skip_presafety and index == start):
            result, event = safety(relative, velocity, omega, rotation, center, target_position, sun_position, scalars[5], inspector_radius, scalars[3], scalars[2], q)
            if event:
                return FALLBACK, index
            scalars[7] = min(scalars[7], result[0])
            scalars[8] = max(scalars[8], norm3(velocity))
            if scalars[0] >= scalars[4]:
                return CONTROL, index
        enabled = plume_mask(relative, rotation, omega, velocity, com, center, nozzle_positions, exhaust_directions, q[0], q[17], q[18])
        now_enabled = plume_mask(relative, rotation, omega, velocity, com, center, nozzle_positions, exhaust_directions, q[0], q[17], 0.0)
        for i in range(count):
            if remaining_on[i] > 0 and not now_enabled[i]:
                return FALLBACK, index
        # pulses
        while pending_head[0] < pending_count[0] and pending_et[pending_head[0]] <= scalars[0]:
            duty[:] = pending_duty[pending_head[0]]
            duty_torque[:] = pending_torque[pending_head[0]]
            pending_head[0] += 1
        on = np.zeros(count)
        if not math.isnan(duty_torque[0]):
            columns = np.empty((6, count))
            candidates = np.zeros(count, dtype=np.bool_)
            fire = np.zeros(count, dtype=np.bool_)
            for i in range(count):
                arm = cross3(nozzle_positions[i] - mass_center, nozzle_directions[i])
                for k in range(3):
                    columns[k, i] = nozzle_directions[i, k] * q[1]
                    columns[3 + k, i] = arm[k] * q[1]
                candidates[i] = remaining_on[i] <= 0 and enabled[i] and duty[i] > 0
            weights = np.array([1.0, 1.0, 1.0, q[43], q[43], q[43]])
            modulate(fire, candidates, wrench_error, columns, duty, h, q[16], weights, q[42])
            for i in range(count):
                credit[i] = 0.0
                if fire[i]:
                    remaining_on[i] = q[16]
        else:
            for k in range(6):
                wrench_error[k] = 0.0
            for i in range(count):
                credit[i] += duty[i] * h
            for i in range(count):
                if remaining_on[i] <= 0 and credit[i] >= q[16] and enabled[i]:
                    remaining_on[i] = q[16]
                    credit[i] -= q[16]
        for i in range(count):
            on[i] = min(h, remaining_on[i]) / h
            remaining_on[i] = max(0.0, remaining_on[i] - h)
            if not enabled[i]:
                credit[i] = 0.0
        thrust = on * q[1]
        fault_active = fault[0] <= scalars[0] and scalars[0] < fault[1]
        if fault_active:
            for i in range(count):
                thrust[i] = thrust[i] * fault[3 + i]
        total_thrust = 0.0
        for i in range(count):
            total_thrust += thrust[i]
        fuel_now = scalars[2]
        requested = total_thrust * h / q[15]
        if requested > scalars[2]:
            return FALLBACK, index
        consumed = min(scalars[2], requested)
        next_fuel = scalars[2] - consumed
        scalars[6] = -consumed / h
        if next_fuel == scalars[2]:
            next_mass, next_center, next_inertia = scalars[5], mass_center, mass_inertia
            mid_mass, com, inertia = scalars[5], mass_center, mass_inertia
        else:
            next_mass, next_center, next_inertia = rigid_body(next_fuel, dry_mass, dry_center, dry_inertia, store_levels, store_centers, store_dimensions)
            mid_mass, com, inertia = rigid_body((scalars[2] + next_fuel) / 2, dry_mass, dry_center, dry_inertia, store_levels, store_centers, store_dimensions)
        force = np.zeros(3)
        torque = np.zeros(3)
        for i in range(count):
            lever = nozzle_positions[i] - com
            moment = cross3(lever, nozzle_directions[i])
            for k in range(3):
                force[k] += nozzle_directions[i, k] * thrust[i]
                torque[k] += moment[k] * thrust[i]
        inertia_rate = (next_inertia - mass_inertia) / h
        transport_force = np.zeros(3)
        transport_torque = np.zeros(3)
        for i in range(count):
            lever = nozzle_positions[i] - com
            flow = thrust[i] / q[15]
            transport_force -= flow * cross3(omega, lever)
            transport_torque -= flow * cross3(lever, cross3(omega, lever))
        relative_mid = relative + velocity * h / 2
        rotation_mid = matmul3(rotation, rotvec_matrix(omega * h / 2))
        # sunlight
        solar_position = target_position + relative_mid
        direction = solar_position - sun_position
        solar_distance = norm3(direction)
        direction = direction / solar_distance
        flux = q[28] * (q[29] / solar_distance) ** 2
        illumination = 1.0
        for i in range(bodies):
            if i != sun_index:
                illumination = min(illumination, shadow_fraction(solar_position, sun_position, positions[i], sun_radius, body_radius[i]))
        body_direction = tmatvec(rotation_mid, direction)
        area = abs(body_direction[0]) * q[31] + abs(body_direction[1]) * q[32] + abs(body_direction[2]) * q[33]
        srp = illumination * flux / q[30] * q[21] * area / mid_mass * direction
        sun_body = tmatvec(rotation_mid, -direction)
        projected = math.hypot(sun_body[0], sun_body[1])
        if projected < 1e-12:
            wing_angle = 0.0
        else:
            theta = math.atan2(-sun_body[0], sun_body[1])
            if theta > math.pi / 2:
                theta -= math.pi
            elif theta < -math.pi / 2:
                theta += math.pi
            wing_angle = max(-q[27], min(q[27], theta))
        wing_cosine = abs(-math.sin(wing_angle) * sun_body[0] + math.cos(wing_angle) * sun_body[1] + 0.0 * sun_body[2])
        rear_cosine = max(0.0, 0.0 * sun_body[0] + -1.0 * sun_body[1] + 0.0 * sun_body[2])
        wing_area = q[23] * q[24] * wing_cosine
        rear_area = q[25] * q[26] * rear_cosine
        total_area = wing_area + rear_area
        power_in = illumination * flux * q[22] * total_area
        srp_torque = cross3(pressure_center - com, tmatvec(rotation_mid, srp) * mid_mass)
        nonspherical = np.zeros(3)
        if has_earth:
            local = tmatvec(earth_rotations[index], target_position + relative_mid - states[index, bodies + 1, :3])
            field, ok = harmonic_acceleration(local, harmonics_degree, harmonics_c, harmonics_s, harmonics_a, harmonics_b, harmonics_gm, harmonics_radius, pole_cosine)
            if not ok:
                return FALLBACK, index
            nonspherical = matvec(earth_rotations[index], field)
        gravity, ok = differential_gravity(relative_mid, target_position, positions, body_gm)
        if not ok:
            return FALLBACK, index
        applied_force = force + transport_force
        applied_torque = torque + srp_torque + transport_torque
        if fault_active:
            applied_force = applied_force + fault[3 + count : 6 + count]
            applied_torque = applied_torque + fault[6 + count : 9 + count]
        acceleration = (
            gravity
            + srp
            + nonspherical
            - non_gravity[index]
            + matvec(rotation_mid, applied_force) / mid_mass
        )
        rhs = applied_torque - matvec(inertia_rate, omega) - cross3(omega, matvec(inertia, omega))
        alpha = np.linalg.solve(inertia, rhs)
        next_relative = relative + velocity * h + acceleration * h * h / 2
        # swept clearance about the target origin and about the target centre; the box lies inside both spheres, so the larger clearance bounds it
        delta = next_relative - relative
        squared = dot3(delta, delta)
        curvature = norm3(acceleration) * h * h / 8
        fraction = min(1.0, max(0.0, -dot3(relative, delta) / squared)) if squared else 0.0
        origin_clearance = norm3(relative + fraction * delta) - (q[41] + inspector_radius) - curvature
        offset = relative - center
        fraction = min(1.0, max(0.0, -dot3(offset, delta) / squared)) if squared else 0.0
        centre_clearance = norm3(offset + fraction * delta) - (q[0] + inspector_radius) - curvature
        clearance = max(origin_clearance, centre_clearance)
        scalars[9] = min(scalars[9], clearance)
        if clearance <= 0:
            return FALLBACK, index
        relative[:] = next_relative
        velocity += acceleration * h
        rotation[:, :] = matmul3(rotation, rotvec_matrix((omega + alpha * h / 2) * h))
        omega += alpha * h
        scalars[2] = next_fuel
        on_sum = 0.0
        for i in range(count):
            on_sum += on[i]
        power_out = q[19] + q[20] * on_sum
        if fault_active:
            power_out += fault[2]
        scalars[3] = min(q[11] * 3600, max(0.0, scalars[3] + (power_in - power_out) * h))
        target_acc = non_gravity[index].copy()
        for i in range(bodies):
            d = positions[i] - target_position
            target_acc += body_gm[i] * d / norm3(d) ** 3
        target_delta_v += target_acc * h
        scalars[0] = left_et + (index + 1) * h
        scalars[1] += 1
        if next_fuel != fuel_now:
            scalars[11] = 1.0
        scalars[5] = next_mass
        mass_center[:] = next_center
        mass_inertia[:, :] = next_inertia
        # safety after the step, at the stepped state and the same environment
        post, event = safety(relative, velocity, omega, rotation, center, target_position, sun_position, next_mass, inspector_radius, scalars[3], scalars[2], q)
        if event:
            return FALLBACK, index
        scalars[7] = min(scalars[7], post[0])
        scalars[8] = max(scalars[8], norm3(velocity))
        if scalars[10] == 1.0:
            outward = relative - center
            radial = survey[3:6]
            tangent = survey[6:9]
            actual = math.atan2(dot3(outward, tangent), dot3(outward, radial))
            step_angle = math.atan2(math.sin(actual - survey[1]), math.cos(actual - survey[1]))
            survey[2] += step_angle
            survey[1] = actual
            ring = q[0] + inspector_radius + q[39]
            survey[0] = min(q[37], survey[0] + q[38] / ring * h)
            if survey[2] >= q[37] - q[40] / ring:
                return FALLBACK, index
        out_state[index, 0] = scalars[0]
        out_state[index, 1] = scalars[1]
        out_state[index, 2:5] = relative
        out_state[index, 5:8] = velocity
        out_state[index, 8:17] = rotation.ravel()
        out_state[index, 17:20] = omega
        out_state[index, 20] = scalars[5]
        out_state[index, 21] = scalars[2]
        out_state[index, 22] = scalars[3]
        out_state[index, 23] = inspector_radius
        out_safety[index, :9] = post
        out_safety[index, 9] = clearance
        out_forces[index, 0:3] = force
        out_forces[index, 3:6] = torque
        out_forces[index, 6:9] = srp
        out_forces[index, 9:12] = nonspherical
        out_forces[index, 12:15] = srp_torque
        out_forces[index, 15:18] = transport_force
        out_forces[index, 18:21] = transport_torque
        out_forces[index, 21] = power_in
        out_forces[index, 22] = power_out
        out_forces[index, 23] = illumination
        out_forces[index, 24] = wing_angle
        out_forces[index, 25] = wing_cosine
        out_forces[index, 26] = rear_cosine
        out_forces[index, 27] = wing_area
        out_forces[index, 28] = rear_area
        out_forces[index, 29] = total_area
        out_forces[index, 30] = consumed
        out_on[index] = on
        out_enabled[index] = enabled
    return DONE, steps

