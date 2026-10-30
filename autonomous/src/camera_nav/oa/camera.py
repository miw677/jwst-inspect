"""Nav camera model. Values copied from the iteration-2 code that flew.

Intrinsics: pose/fresh_d154.py:18-20 (1232x1028, fx=fy=1066.9432974624285,
cx=616, cy=514, no distortion; pixel origin at the image corner, pixel centres
at half-integers).
Mount: flights/contracts/calibration-rig-motion-v3.json key `mount`.
camera_to_body rotation is for the OpenGL camera frame (x right, y up, looking
-z). The optical (OpenCV) frame is GL @ diag(1,-1,-1) (navigation/estimate.py:12).
"""
from dataclasses import dataclass, field
import numpy as np

GL_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass
class NavCamera:
    width: int = 1232
    height: int = 1028
    fx: float = 1066.9432974624285
    fy: float = 1066.9432974624285
    cx: float = 616.0
    cy: float = 514.0
    R_B_Cgl: np.ndarray = field(default_factory=lambda: np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]))
    t_B: np.ndarray = field(default_factory=lambda: np.array([-0.312, 0.2745, 0.025]))

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def R_B_C(self):
        """Body-from-optical-camera rotation."""
        return self.R_B_Cgl @ GL_TO_CV

    def project(self, P_C):
        """Optical-frame points (N,3) to pixels (N,2). Points behind the camera give NaN."""
        P_C = np.atleast_2d(P_C)
        Z = P_C[:, 2]
        uv = np.full((len(P_C), 2), np.nan)
        ok = Z > 1e-6
        uv[ok, 0] = self.fx * P_C[ok, 0] / Z[ok] + self.cx
        uv[ok, 1] = self.fy * P_C[ok, 1] / Z[ok] + self.cy
        return uv

    def in_image(self, uv, margin=0.0):
        return (uv[:, 0] >= margin) & (uv[:, 0] <= self.width - margin) & \
               (uv[:, 1] >= margin) & (uv[:, 1] <= self.height - margin)
