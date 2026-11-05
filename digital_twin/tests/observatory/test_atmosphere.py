"""Verify the sourced atmosphere profile, the measured-BSDF encoding and the scattering shell binding."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from observatory import atmosphere


class HomogeneousMedium:
    """A constant-coefficient layer below a top altitude, for closed-form checks of the shell integral."""

    def __init__(self, scattering, absorption, top):
        self.xp = np
        self.top = top
        self.scattering = np.asarray(scattering, dtype=float)
        self.absorption = np.asarray(absorption, dtype=float)

    def components(self, altitude):
        inside = (altitude <= self.top)[..., None]
        return [np.where(inside, self.scattering, 0.0)]

    def coefficients(self, altitude):
        inside = (altitude <= self.top)[..., None]
        scattering = np.where(inside, self.scattering, 0.0)
        return scattering, scattering + np.where(inside, self.absorption, 0.0)

    def phases(self, cos_scatter):
        return [(atmosphere.RAYLEIGH_PHASE_NORM * (1 + cos_scatter * cos_scatter))[..., None] * np.ones(3)]


class StandardAtmosphereTests(unittest.TestCase):
    def test_published_check_rows_hold(self):
        report = atmosphere.check_standard_atmosphere(atmosphere.config()["standard_atmosphere"])
        self.assertLessEqual(report["worst_relative_error"], report["tolerance"])

    def test_density_falls_monotonically_to_the_domain_top(self):
        definition = atmosphere.config()["standard_atmosphere"]
        z = np.linspace(0.0, definition["domain_top_geometric_m"], 2001)
        density = atmosphere.standard_atmosphere(definition, z)["density_kg_m3"]
        self.assertTrue(np.all(np.diff(density) < 0))

    def test_ozone_column_matches_the_printed_total(self):
        profile = atmosphere.config()["ozone_profile"]
        report = atmosphere.check_ozone_column(profile)
        self.assertLessEqual(abs(report["relative_error"]), profile["column_tolerance_relative"])

    def test_exponential_segment_column_is_exact(self):
        z = np.array([0.0, 1000.0])
        n = np.array([1.0, np.exp(-1.0)])
        self.assertAlmostEqual(atmosphere.segment_column(z, n), 1000.0 * (1 - np.exp(-1.0)), places=9)


class EncodingTests(unittest.TestCase):
    def test_mbsdf_round_trip_and_rejection(self):
        rng = np.random.default_rng(50)
        blocks = {name: rng.random((5, 5, 4, 3)).astype(np.float32) for name in ("reflection", "transmission")}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shell.mbsdf"
            atmosphere.write_mbsdf(path, blocks)
            self.assertTrue(path.read_bytes().startswith(atmosphere.MBSDF_MAGIC))
            decoded = atmosphere.read_mbsdf(path)
            np.testing.assert_array_equal(decoded["MBSDF_DATA_REFLECTION="], blocks["reflection"])
            np.testing.assert_array_equal(decoded["MBSDF_DATA_TRANSMISSION="], blocks["transmission"])
            bad = {**blocks, "reflection": -blocks["reflection"]}
            with self.assertRaises(ValueError):
                atmosphere.write_mbsdf(path, bad)

    def test_lambertian_block_has_unit_albedo(self):
        theta = np.linspace(0.0, np.pi / 2, 181)
        block = np.full((theta.size, theta.size, 91, 3), 1.0 / np.pi)
        np.testing.assert_allclose(atmosphere.directional_albedo(block, theta), 1.0, rtol=1e-4)

    def test_png16_and_log_profile_round_trip(self):
        log_range = 30.0
        values = np.linspace(-log_range, 0.0, 12).reshape(1, 4, 3)
        encoded = atmosphere.encode_log_profile(values, log_range)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.png"
            atmosphere.write_png16(path, encoded)
            np.testing.assert_array_equal(atmosphere.read_png16(path), encoded)
        np.testing.assert_allclose(atmosphere.decode_log_profile(encoded, log_range), values, atol=log_range / 65535.0)


class ShellIntegralTests(unittest.TestCase):
    radius = 6.0e6
    shell = 1.0e4

    def sun_table(self, value=1.0):
        radii = np.linspace(self.radius, self.radius + self.shell, 4)
        cosines = np.linspace(-1.0, 1.0, 5)
        return np.full((radii.size, cosines.size, 3), value), radii, cosines

    def test_thin_layer_backscatter_matches_the_closed_form(self):
        beta = np.array([1e-9, 2e-9, 4e-9])
        medium = HomogeneousMedium(beta, np.zeros(3), self.shell)
        blocks, geometry = atmosphere.single_scatter_mbsdf(medium, self.radius, self.shell, 3, 3, 64, self.sun_table(), 1e-3, np)
        # Sun and view both along the normal: backscatter phase at pi over a path of the shell thickness
        expected = beta * self.shell * atmosphere.RAYLEIGH_PHASE_NORM * 2.0
        np.testing.assert_allclose(blocks["reflection"][0, 0, 0], expected, rtol=1e-4)
        self.assertTrue(bool(geometry["ground"][0]))
        np.testing.assert_allclose(geometry["path_length_m"][0], self.shell, rtol=1e-12)

    def test_view_transmittance_follows_the_path_optical_depth(self):
        extinction = np.array([1e-5, 2e-5, 3e-5])
        medium = HomogeneousMedium(np.zeros(3), extinction, self.shell)
        blocks, geometry = atmosphere.single_scatter_mbsdf(medium, self.radius, self.shell, 7, 3, 64, self.sun_table(), 1e-3, np)
        self.assertEqual(float(np.max(blocks["reflection"])), 0.0)
        expected = np.exp(-extinction[None, :] * geometry["path_length_m"][:, None])
        np.testing.assert_allclose(geometry["view_transmittance"], expected, rtol=1e-9)

    def test_occluded_sun_contributes_nothing(self):
        medium = HomogeneousMedium(np.full(3, 1e-9), np.zeros(3), self.shell)
        blocks, _ = atmosphere.single_scatter_mbsdf(medium, self.radius, self.shell, 3, 3, 16, self.sun_table(0.0), 1e-3, np)
        self.assertEqual(float(np.max(blocks["reflection"])), 0.0)
        self.assertEqual(float(np.max(blocks["transmission"])), 0.0)


class AerosolTests(unittest.TestCase):
    def component(self, scale, slope):
        """A synthetic OPAC-shaped component: power-law extinction, conservative scattering, isotropic volume phase function."""
        wavelength = np.array([400.0, 443.0, 550.0, 700.0, 869.0, 1000.0])
        extinction = scale * (wavelength / 550.0) ** (-slope)
        angles = np.linspace(0.0, 180.0, 37)
        return {
            "wavelength_nm": wavelength,
            "extinction_per_km": extinction,
            "scattering_per_km": extinction.copy(),
            "absorption_per_km": np.zeros_like(extinction),
            "angles_deg": angles,
            "phase_per_km_sr": np.tile(extinction / (4 * np.pi), (angles.size, 1)),
        }

    def test_layer_columns_follow_the_opac_integral(self):
        self.assertAlmostEqual(atmosphere.layer_column_km({"bottom_km": 0.0, "top_km": 2.0, "scale_height_km": 1.0}), 1 - np.exp(-2.0), places=12)
        self.assertAlmostEqual(atmosphere.layer_column_km({"bottom_km": 12.0, "top_km": 35.0, "scale_height_km": None}), 23.0, places=12)
        shape = atmosphere.layer_shape({"bottom_km": 2.0, "top_km": 12.0, "scale_height_km": 8.0}, np.array([0.0, 2000.0, 5000.0, 12000.0]))
        np.testing.assert_allclose(shape, [0.0, np.exp(-0.25), np.exp(-5 / 8), 0.0])

    def test_mixture_sums_numbers_times_components(self):
        a, b = self.component(1e-5, 1.5), self.component(4e-3, 0.1)
        mixture = atmosphere.opac_mixture({"a": (1000.0, a), "b": (10.0, b)})
        np.testing.assert_allclose(mixture["extinction_per_km"], 1000.0 * a["extinction_per_km"] + 10.0 * b["extinction_per_km"])
        np.testing.assert_allclose(mixture["phase_per_km_sr"], 1000.0 * a["phase_per_km_sr"] + 10.0 * b["phase_per_km_sr"])

    def test_boundary_fit_recovers_the_loading_it_was_built_from(self):
        fine, accumulation, coarse = self.component(1e-5, 1.5), self.component(4e-3, 0.1), self.component(0.2, 0.0)
        ratio, column = 1.6e-4, atmosphere.layer_column_km({"bottom_km": 0.0, "top_km": 2.0, "scale_height_km": 1.0})
        background = [{**self.component(3e-3, 1.4), "column_km": 4.4}]
        truth = {"waso": 1200.0, "salt": 30.0}

        def tau(wavelength):
            per_km = truth["waso"] * atmosphere.log_interp(wavelength, fine["wavelength_nm"], fine["extinction_per_km"]) + truth["salt"] * (
                atmosphere.log_interp(wavelength, accumulation["wavelength_nm"], accumulation["extinction_per_km"])
                + ratio * atmosphere.log_interp(wavelength, coarse["wavelength_nm"], coarse["extinction_per_km"])
            )
            return per_km * column + sum(
                atmosphere.log_interp(wavelength, row["wavelength_nm"], row["extinction_per_km"]) * row["column_km"] for row in background
            )

        fitted = atmosphere.fit_boundary_layer(
            {"waso": fine, "ssam": accumulation, "sscm": coarse}, ratio, background, column, {"tau_443": tau(443.0), "tau_869": tau(869.0)}
        )
        self.assertAlmostEqual(fitted["waso_per_cm3"], truth["waso"], places=6)
        self.assertAlmostEqual(fitted["ssam_per_cm3"], truth["salt"], places=6)
        with self.assertRaises(ValueError):
            atmosphere.fit_boundary_layer({"waso": fine, "ssam": accumulation, "sscm": coarse}, ratio, background, column, {"tau_443": 0.0, "tau_869": 0.0})

    def test_packed_field_decoding_and_area_mean(self):
        attributes = {"_FillValue": -32767, "valid_min": 0, "valid_max": 30000, "scale_factor": 1e-4, "add_offset": 0.0}
        alpha_attributes = {"_FillValue": -32767, "valid_min": -30000, "valid_max": 5000, "scale_factor": 1e-4, "add_offset": 2.5}
        aot = np.array([[1000, -32767], [2000, 1000]], dtype=np.int16)
        angstrom = np.array([[-15000, -15000], [-15000, -32767]], dtype=np.int16)
        latitude = np.array([0.0, 60.0])
        mean = atmosphere.modis_aerosol_mean(aot, attributes, angstrom, alpha_attributes, latitude, np)
        self.assertEqual(mean["valid_cells"], 2)
        # weights: cos 0 = 1 for 0.1 and cos 60 = 0.5 for 0.2
        self.assertAlmostEqual(mean["tau_869"], (1.0 * 0.1 + 0.5 * 0.2) / 1.5, places=12)
        self.assertAlmostEqual(mean["tau_443"], mean["tau_869"] * (869.0 / 443.0) ** 1.0, places=12)

    def test_multiple_scattering_vanishes_without_scattering_and_stays_below_one(self):
        radius, top = 6.0e6, 1.0e4
        radii, cosines = np.linspace(radius, radius + top, 4), np.linspace(-1.0, 1.0, 5)
        sun = (np.ones((radii.size, cosines.size, 3)), radii, cosines)
        empty = HomogeneousMedium(np.zeros(3), np.full(3, 1e-5), top)
        psi, stats = atmosphere.multiple_scattering_table(empty, radius, top, sun, radii, cosines, 32, 16)
        self.assertEqual(float(np.max(psi)), 0.0)
        thin = HomogeneousMedium(np.full(3, 1e-6), np.zeros(3), top)
        psi, stats = atmosphere.multiple_scattering_table(thin, radius, top, sun, radii, cosines, 32, 16)
        self.assertGreater(float(np.min(psi)), 0.0)
        self.assertLess(stats["transfer_fraction_max"], 1.0)


class SurfaceIlluminationTests(unittest.TestCase):
    radius, top = 6.0e6, 1.0e3

    def sun(self):
        radii, cosines = np.linspace(self.radius, self.radius + self.top, 4), np.linspace(-1.0, 1.0, 5)
        return np.ones((radii.size, cosines.size, 3)), radii, cosines

    def fields(self):
        from observatory.cli.data import prepare_atmosphere_shell as recipe

        table = "color(0.9, 0.8, 0.7), color(0.1, 0.05, 0.01)"
        return {
            "key": "0" * 16,
            "helpers": recipe.SURFACE_HELPERS.format(ground_direct=table, ground_total=table, cloud_direct=table, cloud_total=table),
            "preview": "UsdPreviewSurface.mdl",
            "preview_sha16": "0" * 16,
            "emission_line": 1,
            "specular_lines": "1-2",
            "ior": "1.5",
            "exponent": "5",
            "emissive_scale": "1133.6",
            "source": "assets/materials/observatory/OceanSurface.mdl",
            "source_sha16": "0" * 16,
        }

    def test_thin_layer_sky_is_half_the_optical_depth(self):
        beta = np.array([1e-9, 2e-9, 4e-9])
        medium = HomogeneousMedium(beta, np.zeros(3), self.top)
        diffuse = atmosphere.sky_irradiance(medium, self.radius, self.top, self.sun(), None, 0.0, np.array([1.0]), 90, 16, 64)
        # with the Sun overhead, a phase function symmetric fore and aft sends half of a thin layer's scattering down
        np.testing.assert_allclose(diffuse[0], beta * self.top / 2, rtol=0.02)
        empty = HomogeneousMedium(np.zeros(3), np.full(3, 1e-5), self.top)
        self.assertEqual(float(np.max(atmosphere.sky_irradiance(empty, self.radius, self.top, self.sun(), None, 0.0, np.array([1.0, 0.5]), 8, 8, 8))), 0.0)

    def test_gain_adds_the_sky_per_unit_projected_beam(self):
        theta = np.radians([0.0, 60.0, 90.0])
        transmittance = np.array([[0.8, 0.7, 0.6], [0.6, 0.5, 0.4], [0.0, 0.0, 0.0]])
        diffuse = np.full((3, 3), 0.05)
        floor = np.cos(np.radians(89.5))
        g = atmosphere.surface_gain(transmittance, diffuse, theta, floor)
        np.testing.assert_allclose(g[0], transmittance[0] + 0.05)
        np.testing.assert_allclose(g[1], transmittance[1] + 0.1)
        np.testing.assert_allclose(g[2], 0.05 / floor)

    def test_ocean_edits_apply_once_and_refuse_a_changed_source(self):
        from observatory.cli.data import prepare_atmosphere_shell as recipe

        source = atmosphere.package_root() / atmosphere.config()["surface"]["ocean_source"]
        text = recipe.ocean_module(source, self.fields())
        self.assertIn("df::tint(tint: ground_direct(mu), base: df::microfacet_beckmann_smith_bsdf(", text)
        self.assertIn("df::diffuse_reflection_bsdf(tint: base_tint * ground_total(mu), roughness: 0.0)", text)
        self.assertIn("df::diffuse_reflection_bsdf(tint: sky_radiance)", text)
        self.assertIn("float mu = sun_cosine_normal(sun_direction);", text)
        self.assertNotIn("state::position(", text)
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "OceanSurface.mdl"
            changed.write_text(source.read_text().replace("roughness: 0.0)", "roughness: 0.1)"))
            with self.assertRaises(ValueError):
                recipe.ocean_module(changed, self.fields())

    def test_surface_module_formats_every_field(self):
        import re

        from observatory.cli.data import prepare_atmosphere_shell as recipe

        text = recipe.SURFACE_MODULE.format(**self.fields())
        self.assertIsNone(re.search(r"\{[a-z_0-9]+\}", text))
        self.assertEqual(re.findall(r"export material (\w+)\(", text), ["EarthLand", "EarthCloud"])
        self.assertIn("lights * math::PI * 1133.6", text)
        self.assertNotIn("state::position(", text)
        self.assertIn("float mu = sun_cosine_vertical(sun_direction);", text)
        self.assertIn("color ground_total(float mu) { return sample_table(color[](color(0.9, 0.8, 0.7)", text)
        cloud = text[text.index("export material EarthCloud("):]
        self.assertIn("geometry: material_geometry(cutout_opacity: c)", cloud)
        self.assertNotIn("scatter_transmit", cloud)

    def test_surface_binds_with_the_sun_and_updates_it(self):
        from pxr import Usd, UsdGeom, UsdShade

        with tempfile.TemporaryDirectory() as tmp:
            record = {
                "identity_key": "0" * 64,
                "surface": {
                    "enabled": True,
                    "module": {"path": str(Path(tmp) / "EarthSurface.mdl"), "sha256": "1" * 64, "materials": ["EarthLand", "EarthCloud"]},
                },
            }
            stage = Usd.Stage.CreateInMemory()
            mesh = UsdGeom.Mesh.Define(stage, "/World/Tile/Surface")
            with self.assertRaises(ValueError):
                atmosphere.bind_surface(stage, mesh.GetPrim(), "/World/Tile/Looks/Land", record, "EarthLand", (0.0, 1.0, 0.0))
            atmosphere.author_vertical(mesh, [[0.0, 0.0, 2.0], [3.0, 4.0, 0.0]])
            np.testing.assert_allclose(
                np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar(atmosphere.VERTICAL_PRIMVAR).Get()), [[0.0, 0.0, 1.0], [0.6, 0.8, 0.0]], atol=1e-7
            )
            look = atmosphere.bind_surface(
                stage, mesh.GetPrim(), "/World/Tile/Looks/Land", record, "EarthLand", (0.0, 1.0, 0.0), textures=[("albedo", Path(tmp) / "color.png", "sRGB")]
            )
            self.assertEqual(UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0].GetPath(), look.GetPath())
            shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Tile/Looks/Land/Surface"))
            self.assertEqual(shader.GetSourceAssetSubIdentifier("mdl"), "EarthLand")
            self.assertEqual(shader.GetInput("albedo").GetAttr().GetColorSpace(), "sRGB")
            summary = json.loads(mesh.GetPrim().GetAttribute("observatory:atmosphereLighting").Get())
            self.assertEqual(summary["shader"], "/World/Tile/Looks/Land/Surface")
            self.assertEqual(atmosphere.update_sun_direction(stage, [summary["shader"], "/World/Missing/Surface"], (1.0, 0.0, 0.0)), 1)
            self.assertEqual(tuple(shader.GetInput("sun_direction").Get()), (1.0, 0.0, 0.0))
            clouds = UsdGeom.Mesh.Define(stage, "/World/Clouds")
            atmosphere.bind_surface(stage, clouds.GetPrim(), "/World/Looks/Clouds", record, "EarthCloud", (1.0, 0.0, 0.0))
            with self.assertRaises(ValueError):
                atmosphere.bind_surface(stage, mesh.GetPrim(), "/World/Tile/Looks/Other", record, "OceanFloor", (1.0, 0.0, 0.0))
            with self.assertRaises(ValueError):
                atmosphere.surface_lighting({"identity_key": "0" * 64})

    def test_sun_direction_ignores_a_translated_origin(self):
        from pxr import Gf, Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        for path, position in (("/World/Bodies/Earth", (1.5e8, 2.0e3, 0.0)), ("/World/Bodies/Sun", (0.0, 0.0, 0.0))):
            UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*position))
        before = atmosphere.sun_direction_world(stage)
        UsdGeom.Xform.Get(stage, "/World").AddTranslateOp().Set(Gf.Vec3d(-1.5e8, 0.0, 0.0))
        np.testing.assert_allclose(atmosphere.sun_direction_world(stage), before, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(before)), 1.0, places=12)


class ShellBindingTests(unittest.TestCase):
    def record(self, tmp):
        module = Path(tmp) / "EarthAtmosphereShell.mdl"
        module.write_text("mdl 1.8;\n")
        return {
            "identity_key": "0" * 64,
            "identity": {"parameters": {"shell_altitude_m": 86000.0}},
            "module": {"path": str(module), "sha256": "", "materials": ["EarthAtmosphereShell", "EarthAtmosphereShellPassThrough"]},
            "mbsdf": {"path": str(Path(tmp) / "atmosphere.mbsdf"), "sha256": "", "bytes": 0},
        }

    def test_shell_binds_without_shadowing_the_planet(self):
        from pxr import Usd, UsdGeom, UsdShade

        with tempfile.TemporaryDirectory() as tmp:
            stage = Usd.Stage.CreateInMemory()
            mesh = UsdGeom.Mesh.Define(stage, "/World/Earth/Atmosphere")
            record = self.record(tmp)
            look, summary = atmosphere.bind_shell(stage, mesh, "/World/Looks/EarthAtmosphere", record)
            prim = mesh.GetPrim()
            self.assertTrue(UsdGeom.PrimvarsAPI(prim).GetPrimvar("doNotCastShadows").Get())
            self.assertEqual(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPath(), look.GetPath())
            shader = UsdShade.Shader(stage.GetPrimAtPath("/World/Looks/EarthAtmosphere/Shell"))
            self.assertEqual(shader.GetSourceAssetSubIdentifier("mdl"), "EarthAtmosphereShell")
            self.assertEqual(prim.GetAttribute("observatory:layer").Get(), "atmosphere")
            self.assertEqual(json.loads(prim.GetAttribute("observatory:atmosphere").Get())["shell"], summary["shell"])
            with self.assertRaises(ValueError):
                atmosphere.bind_shell(stage, mesh, "/World/Looks/Other", record, material="EarthAtmosphereShellLayer")


class LaunchIdentityTests(unittest.TestCase):
    def test_the_launch_identity_follows_only_the_current_medium_and_its_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(atmosphere.pointer_files(root), [])
            base = root / "outputs/atmosphere"
            for key in ("current", "experimental"):
                (base / key / "shell").mkdir(parents=True)
                (base / key / "manifest.json").write_text("{}")
                (base / key / "shell/latest.json").write_text("{}")
            (base / "latest.json").write_text(json.dumps({"manifest": str(base / "current/manifest.json")}))
            self.assertEqual(atmosphere.pointer_files(root), [base / "latest.json", base / "current/shell/latest.json"])
            (base / "current/shell/latest.json").unlink()
            self.assertEqual(atmosphere.pointer_files(root), [base / "latest.json"])


if __name__ == "__main__":
    unittest.main()
