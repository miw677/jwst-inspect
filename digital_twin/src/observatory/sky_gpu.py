"""Double-precision angular astrometry and flux-conserving unresolved-source rasterization."""

import warp as wp


@wp.func
def direction_at(parameters: wp.array2d(dtype=wp.float64), i: int, jyear: wp.float64, observer: wp.vec3d, au_light_time_jyear: wp.float64):
    # ERFA eraPmpx adaptation; complete attribution and BSD terms are retained in vendor/erfa/pmpx.c.
    p = wp.vec3d(parameters[i, 0], parameters[i, 1], parameters[i, 2])
    motion = wp.vec3d(parameters[i, 3], parameters[i, 4], parameters[i, 5])
    elapsed = jyear - parameters[i, 7] + wp.dot(p, observer) * au_light_time_jyear
    return wp.normalize(p + elapsed * motion - parameters[i, 6] * observer)


@wp.kernel
def propagate_directions(
    parameters: wp.array2d(dtype=wp.float64), jyear: wp.float64, observer: wp.vec3d, au_light_time_jyear: wp.float64, directions: wp.array(dtype=wp.vec3d)
):
    i = wp.tid()
    directions[i] = direction_at(parameters, i, jyear, observer, au_light_time_jyear)


@wp.func
def rectangle_corner(x: wp.float64, y: wp.float64):
    return wp.atan2(x * y, wp.sqrt(wp.float64(1.0) + x * x + y * y))


@wp.func
def pixel_solid_angle(x: int, y: int, width: int, height: int, tan_x: wp.float64, tan_y: wp.float64):
    x0 = (wp.float64(2 * x) / wp.float64(width) - wp.float64(1.0)) * tan_x
    x1 = (wp.float64(2 * (x + 1)) / wp.float64(width) - wp.float64(1.0)) * tan_x
    y0 = (wp.float64(2 * y) / wp.float64(height) - wp.float64(1.0)) * tan_y
    y1 = (wp.float64(2 * (y + 1)) / wp.float64(height) - wp.float64(1.0)) * tan_y
    return rectangle_corner(x1, y1) - rectangle_corner(x0, y1) - rectangle_corner(x1, y0) + rectangle_corner(x0, y0)


@wp.kernel
def clear_sky(pixels: wp.array3d(dtype=wp.float32)):
    y, x = wp.tid()
    pixels[y, x, 0] = 0.0
    pixels[y, x, 1] = 0.0
    pixels[y, x, 2] = 0.0
    pixels[y, x, 3] = 1.0


@wp.func
def deposit_star(
    i: int,
    direction: wp.vec3d,
    rgb_flux: wp.array2d(dtype=wp.float32),
    tan_x: wp.float64,
    tan_y: wp.float64,
    width: int,
    height: int,
    exposure: wp.float64,
    pixels: wp.array3d(dtype=wp.float32),
):
    if direction[2] < wp.float64(0.0):
        u = (direction[0] / (-direction[2] * tan_x) + wp.float64(1.0)) * wp.float64(width) / wp.float64(2.0) - wp.float64(0.5)
        v = (wp.float64(1.0) - direction[1] / (-direction[2] * tan_y)) * wp.float64(height) / wp.float64(2.0) - wp.float64(0.5)
        if u > wp.float64(-1.0) and u < wp.float64(width) and v > wp.float64(-1.0) and v < wp.float64(height):
            x0 = int(wp.floor(u))
            y0 = int(wp.floor(v))
            dx = u - wp.float64(x0)
            dy = v - wp.float64(y0)
            for oy in range(2):
                for ox in range(2):
                    x = x0 + ox
                    y = y0 + oy
                    if x >= 0 and x < width and y >= 0 and y < height:
                        wx = dx if ox == 1 else wp.float64(1.0) - dx
                        wy = dy if oy == 1 else wp.float64(1.0) - dy
                        factor = exposure * wx * wy / pixel_solid_angle(x, y, width, height, tan_x, tan_y)
                        for channel in range(3):
                            wp.atomic_add(pixels, y, x, channel, wp.float32(factor) * rgb_flux[i, channel])


@wp.kernel
def raster_stars(
    parameters: wp.array2d(dtype=wp.float64),
    rgb_flux: wp.array2d(dtype=wp.float32),
    jyear: wp.float64,
    observer: wp.vec3d,
    au_light_time_jyear: wp.float64,
    world_to_camera: wp.mat33d,
    tan_x: wp.float64,
    tan_y: wp.float64,
    width: int,
    height: int,
    exposure: wp.float64,
    pixels: wp.array3d(dtype=wp.float32),
):
    i = wp.tid()
    direction = world_to_camera * direction_at(parameters, i, jyear, observer, au_light_time_jyear)
    deposit_star(i, direction, rgb_flux, tan_x, tan_y, width, height, exposure, pixels)


@wp.kernel
def raster_directions(
    directions: wp.array(dtype=wp.vec3d),
    rgb_flux: wp.array2d(dtype=wp.float32),
    world_to_camera: wp.mat33d,
    tan_x: wp.float64,
    tan_y: wp.float64,
    width: int,
    height: int,
    exposure: wp.float64,
    pixels: wp.array3d(dtype=wp.float32),
):
    i = wp.tid()
    deposit_star(i, world_to_camera * directions[i], rgb_flux, tan_x, tan_y, width, height, exposure, pixels)
