"""Protect label and session-layer restoration across semantic refresh failures."""

import asyncio
import unittest

from observatory.semantic_lifecycle import refresh_labels

try:
    from pxr import Sdf, Usd, UsdGeom, UsdSemantics
except ImportError:
    Usd = None


@unittest.skipIf(Usd is None, "current USD semantics schema requires the pinned container")
class SemanticLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.prim = UsdGeom.Cube.Define(self.stage, "/World/Target/Component").GetPrim()
        UsdSemantics.LabelsAPI.Apply(self.prim, "class").CreateLabelsAttr(["inspection_component"])
        UsdSemantics.LabelsAPI.Apply(self.prim, "instance").CreateLabelsAttr(["component_instance"])
        self.root_before = self.stage.GetRootLayer().ExportToString()
        self.renders = []

    async def render(self, phase):
        self.renders.append((phase, self.prim.HasAPI(UsdSemantics.LabelsAPI, "class")))
        await asyncio.sleep(0)

    async def test_two_render_boundaries_restore_exact_layer_and_edit_target(self):
        session = self.stage.GetSessionLayer()
        before = session.ExportToString()
        target = self.stage.GetEditTarget()
        result = await refresh_labels(self.stage, self.render)
        self.assertEqual([row[1] for row in self.renders], [False, True])
        self.assertEqual(result["prims"], 1)
        self.assertEqual(result["taxonomies"], 2)
        self.assertEqual(session.ExportToString(), before)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.root_before)
        self.assertEqual(self.stage.GetEditTarget(), target)

    async def test_existing_session_opinions_and_unrelated_edits_survive(self):
        session = self.stage.GetSessionLayer()
        with Usd.EditContext(self.stage, session):
            self.prim.SetDocumentation("session metadata")
            UsdSemantics.LabelsAPI.Apply(self.prim, "class").GetLabelsAttr().Set(["session_component"])
            UsdGeom.ModelAPI.Apply(self.prim)
        before = session.ExportToString()
        self.stage.SetEditTarget(session)
        result = await refresh_labels(self.stage, self.render)
        self.assertEqual(session.ExportToString(), before)
        self.assertEqual(self.stage.GetEditTarget().GetLayer(), session)
        self.assertEqual(result["prims"], 1)

    async def test_failed_render_restores_labels_before_propagating_error(self):
        before = self.stage.GetSessionLayer().ExportToString()

        async def fail(phase):
            await self.render(phase)
            if len(self.renders) == 1:
                raise RuntimeError("render failed")

        with self.assertRaisesRegex(RuntimeError, "render failed"):
            await refresh_labels(self.stage, fail)
        self.assertEqual([row[1] for row in self.renders], [False, True])
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), before)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.root_before)

    async def test_cancellation_restores_labels_before_propagating(self):
        before = self.stage.GetSessionLayer().ExportToString()

        async def cancel(phase):
            await self.render(phase)
            if len(self.renders) == 1:
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await refresh_labels(self.stage, cancel)
        self.assertEqual([row[1] for row in self.renders], [False, True])
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), before)

    async def test_unrelated_session_edit_during_render_is_not_reverted(self):
        async def edit(phase):
            await self.render(phase)
            if len(self.renders) == 1:
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    self.prim.CreateAttribute("review:note", Sdf.ValueTypeNames.String).Set("preserve")

        await refresh_labels(self.stage, edit)
        self.assertEqual(self.prim.GetAttribute("review:note").Get(), "preserve")
        self.assertEqual(UsdSemantics.LabelsAPI(self.prim, "class").GetLabelsAttr().Get(), ["inspection_component"])

    async def test_unlabelled_stage_is_refused_without_render(self):
        with self.assertRaisesRegex(RuntimeError, "requires authored"):
            await refresh_labels(Usd.Stage.CreateInMemory(), self.render)
        self.assertFalse(self.renders)
