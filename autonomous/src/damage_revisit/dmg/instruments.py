"""Inspector v3 inspection instruments and the Stage 1 observability rule.

Instrument values: /data/shared/assets/digital_twin/inspector_microsat/versions/v3 (payload_selection_v3.json,
inspector_microsat_v3.usda). All inspection instruments look along body +Y, like the navigation camera.

Observability rule (no network): Group 1's damage_detection_v2 verdicts (job 26085, D-apmc5-686) at the 22 m site
range and the ~38-45 m survey range. Resolution follows the footprint law footprint_px = size / (range * IFOV),
which reproduces Group 1's projected_footprint_px (A0501: 1.254 mm, 21.6 m, 23 urad -> 2.53 px).
  - crater, telephoto: observable when footprint >= 2.5 px (5/5 craters of 1.25 mm at 21.6 m; 0/5 at 1.4 px)
  - perforation, telephoto: footprint >= 3.0 px (4/5 at 3.2-5.5 px; 2.5 px mixed; 1.3 px never)
  - tear, LWIR (wide or zoom): range <= 25 m (Group 1 leaf rule: 3/3 at 21.6 and 25 m)
  - all: in frame, line of sight clear, incidence <= MAX_INCIDENCE_DEG from the surface normal.
The incidence limit is our assumption (Group 1 views sit near the normal); it is a declared parameter.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Instrument:
    name: str
    focal_m: float
    pitch_m: float
    px: tuple
    mount_B: tuple          # camera origin in the body frame (m)
    band: str

    @property
    def ifov(self):
        return self.pitch_m / self.focal_m

    @property
    def half_fov(self):
        """Half field of view (rad) along image x and y."""
        return tuple(math.atan(.5 * n * self.pitch_m / self.focal_m) for n in self.px)


SCIENCE = Instrument('science_16mm', 0.016, 3.45e-6, (2464, 2056), (-0.312, 0.2745, 0.025), 'visible')
TELEPHOTO = Instrument('telephoto_150mm', 0.150, 3.45e-6, (2464, 2056), (-0.015, 0.423, -0.006), 'visible')
LWIR_WIDE = Instrument('lwir_14mm', 0.014, 12e-6, (640, 512), (-0.177, 0.2915, 0.079), 'lwir')
LWIR_ZOOM = Instrument('lwir_zoom_72.8mm', 0.0728, 12e-6, (640, 512), (-0.300, 0.312, -0.150), 'lwir')
ALL = (SCIENCE, TELEPHOTO, LWIR_WIDE, LWIR_ZOOM)

MAX_INCIDENCE_DEG = 60.0
CRATER_MIN_PX = 2.5
PERFORATION_MIN_PX = 3.0
TEAR_LWIR_MAX_RANGE_M = 25.0
FRAME_MARGIN = 0.9          # site must sit inside 90 % of the half field of view (pointing margin)


def rule(family, instrument, range_m, footprint_px):
    """Group 1's resolution rule for one site seen by one instrument (geometry checks done by the caller)."""
    if family == 'micrometeoroid_crater':
        return instrument.band == 'visible' and instrument is not SCIENCE and footprint_px >= CRATER_MIN_PX
    if family == 'film_perforation':
        return instrument.band == 'visible' and instrument is not SCIENCE and footprint_px >= PERFORATION_MIN_PX
    if family == 'membrane_or_panel_tear':
        return instrument.band == 'lwir' and range_m <= TEAR_LWIR_MAX_RANGE_M
    return False


def best_range(family, size_m, instrument=TELEPHOTO):
    """Largest range at which the site passes the resolution rule (inf for range-free rules, 0 if never)."""
    if family == 'micrometeoroid_crater':
        return size_m / (CRATER_MIN_PX * instrument.ifov)
    if family == 'film_perforation':
        return size_m / (PERFORATION_MIN_PX * instrument.ifov)
    if family == 'membrane_or_panel_tear':
        return TEAR_LWIR_MAX_RANGE_M
    return 0.0


def in_frame(instrument, d_cam):
    """d_cam: (N,3) unit directions in the camera frame (x right, y down, z forward). Boolean (N,)."""
    hx, hy = instrument.half_fov
    z = d_cam[:, 2]
    ok = z > 1e-6
    ax = np.abs(np.arctan2(d_cam[:, 0], np.where(ok, z, 1)))
    ay = np.abs(np.arctan2(d_cam[:, 1], np.where(ok, z, 1)))
    return ok & (ax <= FRAME_MARGIN * hx) & (ay <= FRAME_MARGIN * hy)
