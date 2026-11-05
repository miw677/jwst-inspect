"""Sample retained ocean reflectance with explicit measured-coverage weighting."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from .common import knob, sha256


class OceanTexture:
    def __init__(self, root, manifest_path=None):
        if manifest_path is None:
            latest = json.loads((Path(root) / "outputs/ocean/color/latest.json").read_text())
            manifest_path = Path(latest["directory"]) / "manifest.json"
        else:
            manifest_path = Path(manifest_path)
            latest = {"directory": str(manifest_path.parent), "sha256": sha256(manifest_path)}
        if sha256(manifest_path) != latest["sha256"]:
            raise ValueError("ocean colour manifest identity changed")
        self.manifest = json.loads(manifest_path.read_text())
        self.identity = latest
        source = Path(self.manifest["texture"])
        record = next(row for row in self.manifest["artifacts"] if row["path"] == str(source))
        if sha256(source) != record["sha256"]:
            raise ValueError("ocean colour texture identity changed")
        self.missing = knob("OBS_OCEAN_MISSING_MODE", "reference_imagery")
        if self.missing not in ("reference_imagery", "unobserved"):
            raise ValueError("ocean missing mode must be reference_imagery or unobserved")
        with rasterio.open(source) as dataset:
            self.width = dataset.width
            self.height = dataset.height
            self.dx = dataset.res[0]
            self.dy = dataset.res[1]
        vrt = source.with_name("periodic.vrt")
        bands = []
        for channel in range(1, 5):
            content = "".join(
                f'<SimpleSource><SourceFilename relativeToVRT="0">{escape(str(source))}</SourceFilename><SourceBand>{channel}</SourceBand><SrcRect xOff="0" yOff="0" xSize="{self.width}" ySize="{self.height}"/><DstRect xOff="{repeat * self.width}" yOff="0" xSize="{self.width}" ySize="{self.height}"/></SimpleSource>'
                for repeat in range(3)
            )
            bands.append(f'<VRTRasterBand dataType="Float32" band="{channel}">{content}</VRTRasterBand>')
        text = f'<VRTDataset rasterXSize="{3 * self.width}" rasterYSize="{self.height}"><SRS>EPSG:4326</SRS><GeoTransform>-540,{self.dx},0,90,0,{-self.dy}</GeoTransform>{"".join(bands)}</VRTDataset>'
        if not vrt.exists():
            temporary = vrt.with_suffix(".tmp")
            temporary.write_text(text)
            temporary.replace(vrt)
        self.dataset = rasterio.open(vrt)

    def sample(self, longitude, latitude, reference_srgb):
        longitude = np.asarray(longitude)
        latitude = np.asarray(latitude)
        if longitude.shape != latitude.shape or longitude.ndim != 2:
            raise ValueError("ocean tile coordinates must be a regular image grid")
        step = float(longitude[0, 1] - longitude[0, 0])
        west = float(longitude[0, 0] - step / 2)
        interior = np.flatnonzero(abs(latitude[:, 0]) < 90)
        if not len(interior):
            raise ValueError("ocean tile contains no interior latitude")
        anchor = interior[0]
        north = float(latitude[anchor, 0] + (anchor + 0.5) * step)
        height, width = longitude.shape
        # Edge replication preserves the source pole row without inventing a new measurement.
        raw_latitude = north - (np.arange(height) + 0.5) * step
        valid = np.flatnonzero(abs(raw_latitude) <= 90)
        window = Window((west + 540) / self.dx, (90 - north) / self.dy, width * step / self.dx, height * step / self.dy)
        pixels = self.dataset.read(window=window, out_shape=(4, height, width), resampling=Resampling.bilinear, boundless=True)
        pixels[:, raw_latitude > 90] = pixels[:, valid[0] : valid[0] + 1]
        pixels[:, raw_latitude < -90] = pixels[:, valid[-1] : valid[-1] + 1]
        pixels = np.moveaxis(pixels, 0, -1)
        coverage = np.clip(pixels[..., 3], 0, 1)
        reference = np.asarray(reference_srgb, dtype=np.float64) / np.iinfo(np.uint8).max
        linear = np.where(reference <= 0.04045, reference / 12.92, ((reference + 0.055) / 1.055) ** 2.4)
        fallback = linear if self.missing == "reference_imagery" else np.zeros_like(linear)
        rgb = pixels[..., :3] + fallback * (1 - coverage[..., None])
        return rgb.astype(np.float32), coverage.astype(np.float32)

    def close(self):
        self.dataset.close()
