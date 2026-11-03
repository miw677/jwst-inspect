"""Write a copy of the iteration-2 nvdiffrast renderer with optional inspection lights:
`renderer.floods` (list of spot lights, world frame, set per capture) and `renderer.headlight`
(a single light at the camera, kept for the 29 Oct prototype).

The light sits at the camera (eye). Every pixel the camera sees is lit by it with
no visible shadow, so no shadow map is needed. Radiance added per pixel:
  BRDF(l = v) * I / r^2 * max(n.v, 0)
where I is the light's radiant intensity in the renderer's irradiance units * m^2.
With renderer.headlight = None the output is bit-identical to the original.

Appearance randomization (training data only, 29 Oct): `renderer.dr_params` (None = off, bit-identical)
perturbs each material (base-colour mix toward a random colour, gain, roughness, metallic) and adds two
kinds of light the raster omits: an environment seen in specular surfaces along the reflection direction
(what makes the gold mirrors bright in path tracing) and indirect bounce light on every surface. Ranges are
set by tools/make_dataset.py --dr.

Usage: python tools/make_headlight_renderer.py <o2>/render/vendor/published_nvdiffrast_capture.py <out.py>
"""
import sys
from pathlib import Path

ANCHOR = "        image = torch.zeros(height * width, 3, device=self.device)\n        image[pixels] = radiance\n"
ANCHOR_MAT = "        alpha = torch.clamp(roughness, min=MIN_ROUGHNESS) ** 2\n"
PATCH_MAT = '''        dr_p = getattr(self, "dr_params", None)
        if dr_p is not None:
            # oa-v3 appearance randomization: per-material colour mix, gain, roughness, metallic
            mix = dr_p["mix"][material][:, None]
            diffuse = torch.clamp((diffuse * (1 - mix) + dr_p["mix_color"][material] * mix) * dr_p["gain"][material], 0.0, 1.0)
            roughness = torch.clamp(roughness * dr_p["rough_mul"][material], 0.02, 1.0)
            metallic = torch.clamp(metallic + dr_p["metal_add"][material], 0.0, 1.0)
'''
PATCH = '''        dr_p = getattr(self, "dr_params", None)   # looked up again: oa.oldstack.SharedRaster applies PATCH alone
        if dr_p is not None:
            # environment in specular surfaces (along the reflection direction) and indirect light, both random
            refl = 2 * (n * view_dir).sum(-1, keepdim=True) * n - view_dir
            env = torch.clamp(dr_p["env_c0"] + (refl * dr_p["env_dir"]).sum(-1), min=0.0)[:, None] * dr_p["env_rgb"]
            fr_env = f0 + (1 - f0) * ((1 - n_dot_v) ** 5)[:, None]
            amb = torch.clamp(dr_p["amb_c0"] + (n * dr_p["amb_dir"]).sum(-1), min=0.0)[:, None] * dr_p["amb_rgb"]
            radiance = radiance + fr_env * env * (1 - alpha)[:, None] + diffuse_albedo * amb
        floods = getattr(self, "floods", None)
        if floods:
            # oa-v3 inspection floodlights: spot lights, no shadows (FAST simplification).
            for fl in floods:
                lp = torch.tensor(fl["pos"], dtype=torch.float32, device=self.device)
                ld = torch.tensor(fl["dir"], dtype=torch.float32, device=self.device)
                to_l = lp - p
                r2f = torch.clamp((to_l * to_l).sum(-1), min=1e-4)
                l = to_l / torch.sqrt(r2f)[:, None]
                ndl = torch.clamp((n * l).sum(-1), min=0.0)
                cos_a = -(l * ld).sum(-1)
                spot = torch.clamp((cos_a - fl["cos_outer"]) / (fl["cos_inner"] - fl["cos_outer"]), 0.0, 1.0)
                half = torch.nn.functional.normalize(view_dir + l, dim=-1)
                ndh = torch.clamp((n * half).sum(-1), min=0.0)
                vdh = torch.clamp((view_dir * half).sum(-1), min=0.0)
                a2f = alpha * alpha
                dd = a2f / (math.pi * (ndh * ndh * (a2f - 1) + 1) ** 2)
                kk = alpha / 2
                nlc = torch.clamp(ndl, min=1e-4)
                gg = (n_dot_v / (n_dot_v * (1 - kk) + kk)) * (nlc / (nlc * (1 - kk) + kk))
                fr = f0 + (1 - f0) * ((1 - vdh) ** 5)[:, None]
                sp = fr * (dd * gg / (4 * n_dot_v * nlc))[:, None]
                radiance = radiance + (diffuse_albedo * INV_PI + sp) * fl["intensity"] * (ndl * spot / r2f)[:, None]
        headlight = getattr(self, "headlight", None)
        if headlight:
            # Camera-mounted light (oa-v3). l = v, so half = v and n.h = n.l = n.v.
            to_eye = eye - p
            r2 = torch.clamp((to_eye * to_eye).sum(-1), min=1e-4)
            n_dot_l = torch.clamp((n * view_dir).sum(-1), min=0.0)
            a2 = alpha * alpha
            d = a2 / (math.pi * (n_dot_l * n_dot_l * (a2 - 1) + 1) ** 2)
            k = alpha / 2
            nl = torch.clamp(n_dot_l, min=1e-4)
            g = (nl / (nl * (1 - k) + k)) ** 2
            spec = f0 * (d * g / (4 * nl * nl))[:, None]
            brdf = diffuse_albedo * INV_PI + spec
            intensity = torch.tensor(headlight["intensity"], dtype=torch.float32, device=self.device)
            radiance = radiance + brdf * intensity * (n_dot_l / r2)[:, None]
'''


def main(src, dst):
    text = Path(src).read_text()
    assert text.count(ANCHOR) == 1 and text.count(ANCHOR_MAT) == 1, "anchor not found exactly once"
    Path(dst).write_text(text.replace(ANCHOR_MAT, PATCH_MAT + ANCHOR_MAT).replace(ANCHOR, PATCH + ANCHOR))
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
