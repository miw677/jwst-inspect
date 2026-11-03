"""FAST-raster approximation of the truth runs' SCI illumination ("fixed_2k").

The truth/FAST/PT missions rendered SCI frames with RTX path tracing under
runtime/native63-working-v1/campaign/native/live_capture.py:configure_lighting('fixed_2k'):
source Sun kept, plus DistantLight Key 30000 rotateXYZ(145,-25,-35), DistantLight Opposing 2000
rotateXYZ(145,-25,145), DomeLight fill 7000. The classic raster has only distant lights and no
ambient term, so shaded sides render pure black (reason=quantized_black) and the RGB quality gate
accepts ~nothing on the bus. This module
  * composes the same two distant lights over the FAST scene in a usda override layer
    (the unchanged renderer's extract() picks them up, with shadow maps), and
  * writes a copy of the unchanged renderer with ONE added unoccluded Lambert dome term
    radiance += diffuse_albedo * dome  (no dome occlusion, no dome specular),
  * leaves everything else (materials, encoding) unchanged; an overall gain is a calibration knob.
"""
from pathlib import Path

O2 = Path('/root/o2')
OUT = Path('/root/v3/data/sci-fixed2k')
ANCHOR = "        image = torch.zeros(height * width, 3, device=self.device)\n        image[pixels] = radiance\n"
PATCH = ("        dome = getattr(self, 'dome_radiance', None)\n"
         "        if dome:\n"
         "            radiance = radiance + diffuse_albedo * float(dome)  # oa-v3 unoccluded Lambert dome fill\n")
USDA = '''#usda 1.0
(
    subLayers = [@/root/o2/scene/space_supported.usdc@]
)
over "World"
{
    def DistantLight "CampaignFixedKey"
    {
        float inputs:angle = 1
        float inputs:intensity = 30000
        float3 xformOp:rotateXYZ = (145, -25, -35)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }
    def DistantLight "CampaignFixedOpposing"
    {
        float inputs:angle = 1
        float inputs:intensity = 2000
        float3 xformOp:rotateXYZ = (145, -25, 145)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }
}
'''
DOME = 7000.0


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    src = (O2/'render/vendor/published_nvdiffrast_capture.py').read_text()
    assert src.count(ANCHOR) == 1, 'renderer anchor changed'
    mod = OUT/'nvdiffrast_capture_fixed2k.py'
    mod.write_text(src.replace(ANCHOR, PATCH+ANCHOR))
    scene = OUT/'space_supported_fixed2k.usda'
    scene.write_text(USDA)
    return scene, mod
