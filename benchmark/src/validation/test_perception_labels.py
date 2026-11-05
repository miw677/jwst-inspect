#!/usr/bin/env python3
"""Tests for label resolution in perception_baseline.py (G2-06).

Covers the three generator vocabularies actually present in this project:
  - factory      : sunshield, optical_telescope, radiators, ... (+ malformed "solar_array,satellite")
  - episode runs : "jwst,sunshield_layer" style comma-joined multi-labels
  - csiu test_run: "telescope"

The bug these guard against: an exact dict lookup with a silent
``NAME2ID.get(cls, 0)`` fallback maps unknown labels to *background*, so real
spacecraft structure is taught to the model as empty space. Measured on the
20-frame factory run, that silently deleted 38.1% of labelled object pixels,
including the telescope mirror (32.69% of object pixels).

Run:  pytest benchmark/src/validation/test_perception_labels.py
  or: python benchmark/src/validation/test_perception_labels.py
"""
import importlib.util
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODPATH = os.path.join(HERE, "..", "perception", "perception_baseline.py")
ALIAS_PATH = os.path.join(HERE, "..", "..", "interface", "class_alias_map.json")


def load_module(**env):
    """Import perception_baseline fresh; its class table is built at import time."""
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        tag = "_".join(f"{k}{v}" for k, v in sorted(env.items())) or "default"
        spec = importlib.util.spec_from_file_location(f"pb_{tag}", MODPATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# --------------------------------------------------------------------------- #
# alias map integrity
# --------------------------------------------------------------------------- #
def test_alias_map_ids_contiguous_and_targets_valid():
    doc = json.load(open(ALIAS_PATH))
    ids = [c["id"] for c in doc["taxonomy"]]
    assert ids == list(range(len(ids))), "class ids must be contiguous from 0 (UNet output layer)"
    names = {c["name"] for c in doc["taxonomy"]}
    assert names >= set(doc["aliases"].values()), "every alias target must exist in the taxonomy"
    assert doc["taxonomy"][0]["name"] == "background", "id 0 must be background"


def test_contract_reconciliation_covers_every_native_class():
    doc = json.load(open(ALIAS_PATH))
    names = {c["name"] for c in doc["taxonomy"]}
    assert names - {"background"} <= set(doc["contract_reconciliation"]), \
        "every native class needs a contract mapping or an explicit null"


# --------------------------------------------------------------------------- #
# native taxonomy (the default)
# --------------------------------------------------------------------------- #
def test_comma_joined_labels_resolve():
    """The headline bug: these were all silently 0 before."""
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("jwst,sunshield_layer") == pb.NAME2ID["sunshield"]
    assert pb.resolve_class("jwst,primary_mirror_segment") == pb.NAME2ID["optical_telescope"]
    for raw in ("jwst,sunshield_layer", "jwst,primary_mirror_segment"):
        assert pb.resolve_class(raw) != 0, f"{raw} must not be background"


def test_background_labels_map_to_zero():
    pb = load_module(TAXONOMY="native")
    for raw in ("BACKGROUND", "UNLABELLED", "background", "jwst,background"):
        assert pb.resolve_class(raw) == 0, raw


def test_qualified_background_does_not_warn():
    """"jwst,background" is background; warning on it would drown the real signal."""
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("jwst,background") == 0
    assert not pb._UNRESOLVED, f"spurious warnings: {pb._UNRESOLVED}"


def test_full_factory_vocabulary_resolves():
    pb = load_module(TAXONOMY="native")
    emitted = ["sunshield", "optical_telescope", "spacecraft_bus", "radiators", "mid_booms",
               "communications", "solar_array", "guidance_sensors", "propulsion",
               "core_covers", "deployment_structure", "cryogenic_system", "satellite"]
    unresolved = [c for c in emitted if pb.resolve_class(c) == 0]
    assert not unresolved, f"factory classes falling to background: {unresolved}"


def test_malformed_factory_label_recovers():
    """The generator emits the literal string 'solar_array,satellite'."""
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("solar_array,satellite") == pb.NAME2ID["solar_array"]


def test_csiu_vocabulary_resolves():
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("telescope") == pb.NAME2ID["optical_telescope"]


def test_unknown_label_backgrounds_and_is_recorded():
    """Silence is the actual defect; an unknown label must be reported."""
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("no_such_component") == 0
    assert "no_such_component" in pb._UNRESOLVED


def test_alias_synonyms_do_not_look_ambiguous():
    """sunshield and sunshield_layer are the same class - not a multi-match."""
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("sunshield,sunshield_layer") == pb.NAME2ID["sunshield"]
    assert not pb._AMBIGUOUS


def test_resolution_is_independent_of_token_order():
    """The generator's token order is not stable: the August run wrote
    'solar_array,satellite' and jwst_synth_v0.1 writes 'satellite,solar_array' for the
    same pixels. Both must resolve to the component, not the whole-vehicle parent."""
    pb = load_module(TAXONOMY="native")
    a = pb.resolve_class("solar_array,satellite")
    b = pb.resolve_class("satellite,solar_array")
    assert a == b == pb.NAME2ID["solar_array"], (a, b)
    # the parent alone still resolves to itself - it is a real class, just a losing one
    assert pb.resolve_class("satellite") == pb.NAME2ID["satellite_unspecified"]


def test_generic_class_loses_only_to_a_specific_one():
    pb = load_module(TAXONOMY="native")
    assert pb.resolve_class("satellite,spacecraft_bus") == pb.NAME2ID["spacecraft_bus"]
    assert pb.resolve_class("satellite,no_such_thing") == pb.NAME2ID["satellite_unspecified"]


def test_genuine_multi_match_warns_and_takes_first():
    pb = load_module(TAXONOMY="native")
    # two specific classes: still ambiguous, but the winner is now the lower taxonomy id
    # rather than whichever token came first, so it is reproducible across versions
    lo = min(("solar_array", "spacecraft_bus"), key=lambda n: pb.NAME2ID[n])
    assert pb.resolve_class("solar_array,spacecraft_bus") == pb.NAME2ID[lo]
    assert pb.resolve_class("spacecraft_bus,solar_array") == pb.NAME2ID[lo]
    assert "solar_array,spacecraft_bus" in pb._AMBIGUOUS


# --------------------------------------------------------------------------- #
# contract taxonomy: still supported, and documents why it is not the default
# --------------------------------------------------------------------------- #
def test_contract_mode_keeps_contract_names_intact():
    """Aliases must not coarsen contract names when the contract table is active.

    Updated 2026-09-19 for semantic_labels_v1: 17 classes plus background, and
    sunshield_layer (v0) is sunshield_membrane (v1). v0 and v1 reuse ten ids for
    different components, so these assertions are version-specific by design.
    """
    pb = load_module(TAXONOMY="contract")
    assert pb.NUM_CLASSES == 18, pb.NUM_CLASSES
    assert pb.resolve_class("jwst,primary_mirror_segment") == pb.NAME2ID["primary_mirror_segment"]
    assert pb.resolve_class("jwst,sunshield_membrane") == pb.NAME2ID["sunshield_membrane"]


def test_contract_mode_deletes_the_mirror_as_documented():
    """Regression-documents the flaw behind decision D6: the factory's single
    'optical_telescope' semantic has no contract class, so under TAXONOMY=contract
    32.69% of object pixels become background.

    Still true under semantic_labels_v1 (checked 2026-09-19). v1 names the parts
    differently again - primary_mirror_segment, sunshield_boom, propulsion_component -
    so the factory's emitted names miss it just as they missed v0. Adopting v1 fixes the
    vocabulary we publish against; it does not make contract mode trainable until the
    alias map carries factory-name -> v1-name entries. That mapping is G2-19 work."""
    pb = load_module(TAXONOMY="contract")
    assert pb.resolve_class("optical_telescope") == 0
    for orphan in ("radiators", "mid_booms", "propulsion", "core_covers", "cryogenic_system"):
        assert pb.resolve_class(orphan) == 0, f"{orphan} unexpectedly present in contract table"


# --------------------------------------------------------------------------- #
# sidecar shapes
# --------------------------------------------------------------------------- #
def test_label_entries_handles_both_sidecar_shapes():
    pb = load_module(TAXONOMY="native")
    flat = {"(0, 0, 0, 255)": {"class": "UNLABELLED"},
            "(27, 186, 239, 255)": {"class": "jwst,sunshield_layer"}}
    wrapped = {"colorized": True, "classes": flat}
    with tempfile.TemporaryDirectory() as d:
        for name, payload in (("flat.json", flat), ("wrapped.json", wrapped)):
            path = os.path.join(d, name)
            json.dump(payload, open(path, "w"))
            cmap = pb.color_map(path)
            assert cmap[(0, 0, 0)] == 0
            assert cmap[(27, 186, 239)] == pb.NAME2ID["sunshield"], name


def test_renderer_and_taxonomy_knobs_are_validated():
    for bad in ({"TAXONOMY": "nonsense"}, {"RENDERER": "nonsense"}):
        try:
            load_module(**bad)
        except SystemExit:
            continue
        raise AssertionError(f"expected SystemExit for {bad}")


def test_frame_knobs_flattens_generator_settings():
    PB = load_module()
    d = tempfile.mkdtemp()
    json.dump({"cameras": {"/root/Camera/Camera": {"distance": 70.1, "azimuth_deg": 86.6, "elevation_deg": -8.8,
                                                   "distance_scale": 2.47}},
               "lights": {"/root/A": {"intensity": 353.2, "color_temperature": 6402.5,
                                      "randomization": {"intensity_scale": 1.11}},
                          "/root/env": {"intensity": 1.0}},
               "materials": {"seed": 50, "active_material_count": 45, "materials": {}},
               "experiment": {"seed": 50, "renderer_mode": "RealTimePathTracing"}},
              open(os.path.join(d, "frame_0007.json"), "w"))
    k = PB.frame_knobs(os.path.join(d, "rgb_rt_0007.png"))
    assert k["cam_distance"] == 70.1 and k["cam_azimuth_deg"] == 86.6 and k["cam_elevation_deg"] == -8.8
    assert k["light_intensity"] == 353.2 and k["light_intensity_scale"] == 1.11 and k["n_lights"] == 2
    assert k["material_seed"] == 50 and k["experiment_seed"] == 50 and k["renderer_mode"] == "RealTimePathTracing"
    assert PB.frame_knobs(os.path.join(d, "rgb_rt_9999.png")) == {}   # no sidecar -> no knobs, no crash


def test_null_net_predicts_one_class_everywhere():
    import torch
    PB = load_module()
    net = PB.NullNet(PB.NUM_CLASSES, 3)
    pred = net(torch.zeros(2, 3, 16, 16)).argmax(1)
    assert pred.shape == (2, 16, 16) and bool((pred == 3).all())


def test_checkpoint_round_trip_restores_epoch_best_and_history():
    """A resume must restore where the run was, not just the weights."""
    PB = load_module()
    import tempfile, torch
    net = torch.nn.Linear(4, 3)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    # take a step so the optimizer has real state to round-trip
    net(torch.zeros(2, 4)).sum().backward()
    opt.step()
    history = [{"epoch": 1, "val_mIoU": 0.25}, {"epoch": 2, "val_mIoU": 0.40}]
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/ckpt_last.pt"
        PB.save_checkpoint(path, net, opt, epoch=2, best=0.40, fp="abc123", history=history)
        fresh = torch.nn.Linear(4, 3)
        fresh_opt = torch.optim.Adam(fresh.parameters(), lr=1e-3)
        ep, best, hist = PB.load_checkpoint(path, fresh, fresh_opt, "cpu", "abc123")
        assert ep == 2, ep
        assert abs(best - 0.40) < 1e-9, best
        assert [h["epoch"] for h in hist] == [1, 2], hist
        for a, b in zip(net.parameters(), fresh.parameters()):
            assert torch.equal(a, b), "weights did not round-trip"


def test_checkpoint_from_another_configuration_is_refused():
    """Resuming across datasets, splits or image sizes would silently merge two
    experiments into one reported run. It must fail loudly instead."""
    PB = load_module()
    import tempfile, torch
    net = torch.nn.Linear(4, 3)
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/ckpt_last.pt"
        PB.save_checkpoint(path, net, None, epoch=1, best=0.1, fp="run-A", history=[])
        try:
            PB.load_checkpoint(path, net, None, "cpu", "run-B")
        except SystemExit as e:
            assert "run-A" in str(e) and "run-B" in str(e), str(e)
        else:
            raise AssertionError("a mismatched checkpoint was accepted")


def test_atomic_checkpoint_leaves_no_partial_file():
    """A checkpoint interrupted mid-write must not be left half-readable."""
    PB = load_module()
    import os, tempfile, torch
    net = torch.nn.Linear(4, 3)
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/ckpt_last.pt"
        PB.save_checkpoint(path, net, None, epoch=1, best=0.1, fp="x", history=[])
        assert os.path.exists(path)
        assert not os.path.exists(path + ".tmp"), "temp file survived the write"


def test_packed_color_mapping_matches_the_per_class_loop():
    """The fast target builder must be byte-identical to the loop it replaced.

    The packed key is exact for 8-bit channels, so any difference here is a bug rather
    than a rounding artifact - and a wrong target mask would corrupt every metric
    downstream while still looking like a plausible result.
    """
    import numpy as np
    pb = load_module()
    rng = np.random.default_rng(0)
    cmap = {(0, 0, 0): 0, (255, 0, 0): 1, (0, 255, 0): 2, (12, 34, 56): 3, (255, 255, 255): 4}
    colors = list(cmap)
    idx = rng.integers(0, len(colors), size=(64, 64))
    seg = np.array([[colors[i] for i in row] for row in idx], dtype=np.uint8)

    slow = np.zeros((64, 64), dtype=np.int64)
    for color, cid in cmap.items():
        slow[np.all(seg == np.array(color, dtype=seg.dtype), axis=-1)] = cid

    assert np.array_equal(pb.colors_to_ids(seg, cmap), slow)


def test_packed_color_mapping_leaves_unlisted_colours_as_background():
    """A colour absent from the map must fall to background, as the loop did."""
    import numpy as np
    pb = load_module()
    seg = np.full((8, 8, 3), 77, dtype=np.uint8)   # not in the map
    out = pb.colors_to_ids(seg, {(255, 0, 0): 3})
    assert out.sum() == 0, "an unmapped colour must not pick up a class id"


# --------------------------------------------------------------------------- #
# taxonomy mismatch refusal
# --------------------------------------------------------------------------- #

def _items_for(names):
    """One fake dataset item per label name, shaped as index_dataset() yields them."""
    import tempfile as _tf
    handle = _tf.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"colorized": True,
               "classes": {f"({i + 1}, 0, 0, 255)": {"class": n}
                           for i, n in enumerate(names)}}, handle)
    handle.close()
    return [(None, None, handle.name, None)]


def test_audit_refuses_a_taxonomy_that_backgrounds_most_of_the_vocabulary():
    """The failure this prevents looks like a result, not an error.

    Unmatched names become background, so the model learns background: pixel accuracy
    stays high while mIoU over the real classes collapses, which reads as a weak model
    rather than as discarded labels. The Group 1 scene emits v1 names natively, so
    running it under the native table would background every class.
    """
    pb = load_module(TAXONOMY="native")
    v1_names = ["primary_mirror_segment", "secondary_mirror", "sunshield_membrane",
                "isim_enclosure", "star_tracker", "antenna_dish", "thermal_blanket"]
    try:
        pb.audit_labels(_items_for(v1_names))
    except SystemExit as exc:
        assert "TAXONOMY=native" in str(exc), exc
        assert "background" in str(exc), exc
    else:
        raise AssertionError("audit_labels accepted a vocabulary it cannot resolve")


def test_audit_accepts_the_vocabulary_that_matches_the_table():
    """The same names under the contract table resolve, so the run proceeds."""
    pb = load_module(TAXONOMY="contract")
    v1_names = ["primary_mirror_segment", "secondary_mirror", "sunshield_membrane",
                "isim_enclosure", "star_tracker", "antenna_dish", "thermal_blanket"]
    present = pb.audit_labels(_items_for(v1_names))
    assert len(present) >= len(v1_names) - 1, present


def test_a_dataset_missing_a_few_classes_is_not_refused():
    """The guard tests for a majority failing, not for perfect coverage.

    A run whose frames happen to omit some classes is ordinary; refusing it would make
    the check useless. Only a wrong vocabulary trips this.
    """
    pb = load_module(TAXONOMY="contract")
    present = pb.audit_labels(_items_for(["primary_mirror_segment", "secondary_mirror"]))
    assert present, "a partial but correct vocabulary must still be accepted"


def test_the_refusal_can_be_overridden_for_a_deliberate_experiment():
    pb = load_module(TAXONOMY="native", ALLOW_UNRESOLVED_MAJORITY="1")
    # Two names resolve under the native table, so `present` is non-empty and only the
    # majority rule is in play; with the override it must return rather than exit.
    present = pb.audit_labels(_items_for(
        ["sunshield", "optical_telescope", "primary_mirror_segment", "secondary_mirror",
         "isim_enclosure", "star_tracker", "antenna_dish"]))
    assert isinstance(present, list)


# --------------------------------------------------------------------------- #
# group2 taxonomy: the contract's group2_mask families
# --------------------------------------------------------------------------- #
def _contract_doc():
    pb = load_module(TAXONOMY="group2")
    return pb, json.load(open(pb.CONTRACT_PATH))


def test_group2_families_come_from_the_contract():
    pb, doc = _contract_doc()
    families = {meta["group2_mask"] for meta in doc["classes"].values()}
    assert set(pb.NAME2ID) == families | {"background"}
    assert sorted(pb.NAME2ID.values()) == list(range(len(pb.NAME2ID))), "ids contiguous from 0"
    assert pb.NAME2ID["background"] == 0


def test_every_contract_class_resolves_to_its_family():
    pb, doc = _contract_doc()
    for name, meta in doc["classes"].items():
        assert pb.resolve_class(name) == pb.NAME2ID[meta["group2_mask"]], name
    assert not pb._UNRESOLVED


def test_group2_core_classes_are_all_scorable():
    pb, _ = _contract_doc()
    declared = json.load(open(ALIAS_PATH))["group2_core_classes"]
    assert pb.CORE_CLASSES == declared, "every declared core family must exist in the table"


def test_group2_audit_accepts_the_contract_vocabulary():
    pb, doc = _contract_doc()
    present = pb.audit_labels(_items_for(list(doc["classes"])))
    assert {"sunshield", "mirror", "bus"} <= set(present)


def test_native_core_is_unchanged_by_the_group2_mode():
    pb = load_module(TAXONOMY="native")
    assert pb.CORE_CLASSES == json.load(open(ALIAS_PATH))["core_classes"]



# --------------------------------------------------------------------------- #
# native resolution (1080p input, scoring at label resolution)
# --------------------------------------------------------------------------- #
def test_image_sides_must_divide_by_eight():
    try:
        load_module(IMG_W=1916, IMG_H=1080)
    except SystemExit as e:
        assert "divisible by 8" in str(e)
        return
    raise AssertionError("a 1916-wide input was accepted; the UNet would misalign its skips")


def test_unet_keeps_a_non_square_size_divisible_by_eight():
    import torch
    pb = load_module(IMG_W=240, IMG_H=136)
    out = pb.UNet(pb.NUM_CLASSES).eval()(torch.zeros(1, 3, 136, 240))
    assert tuple(out.shape[-2:]) == (136, 240)
    assert pb.IMG_TAG == "240x136"


def test_square_size_keeps_its_old_tag():
    assert load_module(IMG_SIZE=512).IMG_TAG == 512


def test_evaluate_scores_at_the_label_resolution():
    import torch
    pb = load_module(IMG_W=64, IMG_H=32)

    class Const(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(x.shape[0], pb.NUM_CLASSES, x.shape[2], x.shape[3])
            logits[:, 1] = 1.0
            return logits

    x = torch.zeros(1, 3, 32, 64)
    y = torch.ones(1, 128, 256, dtype=torch.int64)
    _, _, frames = pb.evaluate(Const(), [(x, y)], "cpu", full=True)
    m = frames[0].m
    assert sum(map(sum, m)) == 128 * 256, "predictions were not upsampled to the label size"
    assert m[1][1] == 128 * 256

if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
