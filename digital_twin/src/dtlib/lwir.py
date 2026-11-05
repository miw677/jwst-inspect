"""Uncooled microbolometer long-wave infrared camera on the GPU: band radiance from temperature and emittance, specular reflections traced through the scene with NVIDIA Warp, the diffraction and pixel MTF, and a datasheet's temporal, column and row noise."""

import os

import numpy as np
import warp as wp

PLANCK_H, LIGHT_C, BOLTZMANN_K = 6.62607015e-34, 2.99792458e8, 1.380649e-23  # SI 2019 exact constants


def lwir_knobs(run_mode):
    """Knobs of the camera model, read from the environment with their documented defaults."""
    full = run_mode == "full"
    return {"lens": os.environ.get("DT_LWIR_LENS", "lens_640_as50"),  # datasheet lens row; the default is the widest standard lens nearest the RGB camera's field
            "grade": os.environ.get("DT_LWIR_GRADE", "industrial"),  # datasheet camera grade, which sets the noise limits
            "band_samples": int(os.environ.get("DT_LWIR_BAND_SAMPLES", "400" if full else "100")),  # wavelength samples of the band integral
            "t_ref_k": float(os.environ.get("DT_LWIR_NEDT_REF_K", "300")),  # scene temperature at which the datasheet noise limits are read; the datasheet's own test temperature is not a matched fact
            "max_bounces": int(os.environ.get("DT_LWIR_MAX_BOUNCES", "8")),  # specular bounces followed per pixel
            "offset_m": float(os.environ.get("DT_LWIR_RAY_OFFSET_M", "1e-5")),
            "seed": int(os.environ.get("DT_SEED", "50"))}


def band_radiance(temp_k, lo_m, hi_m, samples, xp=np):
    """Planck radiance integrated over a wavelength band, W m^-2 sr^-1, for every temperature in temp_k."""
    lam = xp.linspace(lo_m, hi_m, samples)
    t = xp.maximum(xp.asarray(temp_k, dtype=xp.float64)[..., None], 1e-3)
    spectral = 2 * PLANCK_H * LIGHT_C**2 / lam**5 / xp.expm1(PLANCK_H * LIGHT_C / (lam * BOLTZMANN_K * t))
    return xp.trapezoid(spectral, lam, axis=-1)


def radiance_to_temperature(radiance, lo_m, hi_m, samples, t_grid, xp=np):
    """Apparent temperature of a band radiance by inverting the monotone band integral on a temperature grid."""
    table = band_radiance(t_grid, lo_m, hi_m, samples, xp)
    return xp.interp(xp.asarray(radiance), table, xp.asarray(t_grid))


def camera_rays(position, forward, up, focal_m, pixel_m, nx, ny):
    """Pinhole rays through every pixel centre; row 0 is the top of the image."""
    f = np.asarray(forward, dtype=np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    ix, iy = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * pixel_m, ((ny - 1) / 2 - np.arange(ny)) * pixel_m)
    d = f[None, None, :] * focal_m + ix[..., None] * r + iy[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.broadcast_to(np.asarray(position, dtype=np.float64), d.shape).reshape(-1, 3), d.reshape(-1, 3)


@wp.func
def _face_eps(face: int, d: wp.vec3, tri_n: wp.array(dtype=wp.vec3), sunward: wp.array(dtype=wp.int32), slot: wp.array(dtype=wp.int32),
              eps_sun: wp.array(dtype=float), eps_space: wp.array(dtype=float)):
    hit_front = wp.dot(d, tri_n[face]) < 0.0
    if hit_front == (sunward[face] != 0):
        return eps_sun[slot[face]]
    return eps_space[slot[face]]


@wp.kernel
def _render(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), tri_n: wp.array(dtype=wp.vec3), sunward: wp.array(dtype=wp.int32),
            slot: wp.array(dtype=wp.int32), eps_sun: wp.array(dtype=float), eps_space: wp.array(dtype=float), face_radiance: wp.array(dtype=float), known: wp.array(dtype=wp.int32),
            max_bounces: int, offset: float, radiance: wp.array(dtype=float), first_face: wp.array(dtype=wp.int32), unknown: wp.array(dtype=float)):
    # emitted radiance of every face along the specular path, weighted by the reflectance before it; deep space contributes nothing in the band
    tid = wp.tid()
    o = origins[tid]
    d = dirs[tid]
    # Warp mutates a loop-carried variable only when it is declared with its type constructor
    throughput = float(1.0)  # noqa: UP018
    acc = float(0.0)  # noqa: UP018
    lost = float(0.0)  # noqa: UP018
    escaped = int(0)  # noqa: UP018
    first_face[tid] = -1
    for bounce in range(max_bounces):
        q = wp.mesh_query_ray(mesh, o, d, 1.0e6)
        if not q.result:
            escaped = 1
            break
        f = q.face
        if bounce == 0:
            first_face[tid] = f
        eps = _face_eps(f, d, tri_n, sunward, slot, eps_sun, eps_space)
        if known[f] == 0:
            # a face of unsourced temperature: its emitted share is recorded as unknown rather than guessed
            lost = lost + throughput * eps
        else:
            acc = acc + throughput * eps * face_radiance[f]
        throughput = throughput * (1.0 - eps)
        x = wp.mesh_eval_position(mesh, f, q.u, q.v)
        nf = -wp.sign(wp.dot(d, tri_n[f])) * tri_n[f]
        d = d - 2.0 * wp.dot(d, nf) * nf
        o = x + offset * nf
    # a path that runs out of bounces before reaching deep space leaves its remaining weight unresolved, which counts as unknown
    if escaped == 0:
        lost = lost + throughput
    radiance[tid] = acc
    unknown[tid] = lost


def render(mesh, tri_n, sunward, slot, eps_sun, eps_space, face_radiance, known, origins, dirs, knobs, device="cuda:0"):
    """Scene radiance per pixel, the first face each pixel sees, and the fraction of its radiance owed to faces of unknown temperature."""
    n = len(origins)
    rad, first, unk = wp.zeros(n, dtype=float, device=device), wp.zeros(n, dtype=wp.int32, device=device), wp.zeros(n, dtype=float, device=device)
    wp.launch(_render, dim=n, inputs=[mesh.id, wp.array(origins.astype(np.float32), dtype=wp.vec3, device=device), wp.array(dirs.astype(np.float32), dtype=wp.vec3, device=device),
                                      tri_n, sunward, slot, wp.array(np.asarray(eps_sun, dtype=np.float32), dtype=float, device=device),
                                      wp.array(np.asarray(eps_space, dtype=np.float32), dtype=float, device=device), wp.array(face_radiance.astype(np.float32), dtype=float, device=device),
                                      wp.array(known.astype(np.int32), dtype=wp.int32, device=device), knobs["max_bounces"], knobs["offset_m"], rad, first, unk], device=device)
    return rad.numpy().astype(np.float64), first.numpy(), unk.numpy().astype(np.float64)


def optics_mtf(nx, ny, pixel_m, f_number, wavelength_m, xp=np):
    """Diffraction MTF of a circular aperture at one wavelength times the pixel-aperture MTF, on the image's FFT frequency grid."""
    fx, fy = xp.meshgrid(xp.fft.fftfreq(nx, d=pixel_m), xp.fft.fftfreq(ny, d=pixel_m))
    rho = xp.sqrt(fx**2 + fy**2)
    cutoff = 1.0 / (wavelength_m * f_number)
    nu = xp.clip(rho / cutoff, 0.0, 1.0)
    diffraction = 2 / np.pi * (xp.arccos(nu) - nu * xp.sqrt(1 - nu**2))
    return diffraction * xp.abs(xp.sinc(fx * pixel_m) * xp.sinc(fy * pixel_m))


def sensor_frame(radiance_img, lens, noise_mk, lo_m, hi_m, pixel_m, knobs, rng, xp=np):
    """Detected frame: the radiance blurred by the optics MTF, then the datasheet temporal, column and row noise scaled by (f/#)^2 / transmission and taken to radiance at the reference temperature."""
    ny, nx = radiance_img.shape
    mtf = optics_mtf(nx, ny, pixel_m, lens["f_number"], 0.5 * (lo_m + hi_m), xp)
    blurred = xp.real(xp.fft.ifft2(xp.fft.fft2(radiance_img) * mtf))
    scale = lens["f_number"] ** 2 / lens["transmission"]
    t_ref = knobs["t_ref_k"]
    dl_dt = float(band_radiance(t_ref + 0.5, lo_m, hi_m, knobs["band_samples"]) - band_radiance(t_ref - 0.5, lo_m, hi_m, knobs["band_samples"]))
    sig = {k: v * 1e-3 * scale * dl_dt for k, v in noise_mk.items()}
    noisy = blurred + rng.normal(0, sig["temporal"], (ny, nx)) + rng.normal(0, sig["column"], (1, nx)) + rng.normal(0, sig["row"], (ny, 1))
    return noisy, {"nedt_scale": scale, "dl_dt_w_m2_sr_k": dl_dt, "sigma_radiance": sig, "mtf_nyquist": float(mtf[0, nx // 2]) if nx > 1 else None}
