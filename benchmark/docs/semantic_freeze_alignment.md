# Semantic contract freeze — what Group 2 needs aligned

Chloe Seo · G2-06 perception baselines · 2026-09-03
Freeze date: **2026-09-04**. After it, per `semantic_labels_v1.json`:
*"a change after the September 4 freeze is a versioned interface change announced at the all-hands."*

## Correction first

I previously wrote that Group 1 had not supplied a CAD→contract reconciliation. **That was
wrong.** The top-level `group2_mapping` key is only a rule statement, but **every class
carries a `group2_mask` field**, and that is the mapping. Group 1 delivered it; I looked at
the wrong key.

`semantic_labels_v1.json` (frozen by run `20260822T001753Z_week_04_full`) defines **17
leaf classes, 16 present in the hierarchy**, grouped into **9 `group2_mask` families**:

| family | leaf classes |
|---|---|
| `structure` | secondary_support_strut, mirror_backplane_support, deployment_tower, stray_light_baffle, unclassified_structure |
| `bus` | spacecraft_bus, isim_enclosure, propulsion_component |
| `mirror` | primary_mirror_segment, secondary_mirror |
| `sunshield` | sunshield_membrane, sunshield_boom |
| `solar_array` | solar_array_panel |
| `antenna` | antenna_dish |
| `sensor` | star_tracker |
| `mli` | thermal_blanket |
| `inspector` | inspector_body |

Also resolved in v1: `renderer_schema` states the `semanticClass` token now carries the
same value as `semantics:labels:class`, which closes the original mismatch that made every
mask empty.

## Where this leaves G2-06

Nothing we report survives the rename. Of the four core classes the bar currently uses —
`sunshield`, `optical_telescope`, `spacecraft_bus`, `radiators` — **only `spacecraft_bus`
exists in v1**. `optical_telescope` has no v1 equivalent at all: it is a CAD group name
that spans `mirror` and parts of `structure`. There is no `radiators`.

So the bar has to be restated in v1 terms before it can be quoted, and that restatement is
what needs agreeing before tomorrow.

## The five things to align on

### 1. Does the bar report families or leaves?

**Proposal: report `mIoU` over `group2_mask` families for the acceptance bar, and per-leaf
IoU underneath it as diagnostics.**

Measured argument, from v0.1's object-pixel distribution mapped through the proposal:

| | classes ≥ 2% of object pixels |
|---|---|
| CAD leaves | **5 of 14** |
| `group2_mask` families | **5 of 8** |

Aggregation does not conjure signal, but it moves the right things: `sunshield_boom` folds
into `sunshield`, `propulsion_component` and `isim_enclosure` into `bus`, and the small
structural classes into `structure`. Our error analysis showed IoU collapses to 0.000
below ~200 px/frame; families lift several leaves over that line while keeping the label
set physically meaningful.

It does not rescue everything: `antenna`, `sensor` and `inspector` are single-member
families and stay small. Those should be reported and expected to be weak, not folded
further.

**Needs: Yaimara (owns anomaly classes and shares the taxonomy), Chenchen (contract).**

### 2. The CAD→v1 map for already-published data

`jwst_synth_v0.1` renders `3D_world_baseline/satellite_and_telescope.usdz`, not Group 1's
scene, so it emits CAD group names. Until generation switches, anything measured on v0.1
needs this map. Proposal, with the genuinely uncertain rows marked:

| CAD name emitted | → v1 leaf | family | confidence |
|---|---|---|---|
| `sunshield` | `sunshield_membrane` | sunshield | clear |
| `mid_booms` | `sunshield_boom` | sunshield | clear |
| `spacecraft_bus` | `spacecraft_bus` | bus | clear |
| `solar_array` | `solar_array_panel` | solar_array | clear |
| `communications` | `antenna_dish` | antenna | clear |
| `guidance_sensors` | `star_tracker` | sensor | clear |
| `propulsion` | `propulsion_component` | bus | clear |
| `deployment_structure` | `deployment_tower` | structure | clear |
| `satellite` | `unclassified_structure` | structure | clear |
| `optical_telescope` | **spans `mirror` + `structure`** | — | **UNRESOLVED** |
| `radiators` | `thermal_blanket`? | mli | **UNRESOLVED** |
| `core_covers` | `thermal_blanket`? | mli | **UNRESOLVED** |
| `cryogenic_system` | `isim_enclosure`? | bus | **UNRESOLVED** |

`optical_telescope` is 18.71% of object pixels and cannot be split without the scene — it
is one CAD group covering geometry that v1 separates. **It is not resolvable by mapping**;
it needs generation against Group 1's scene.

**Needs: Arturo (knows what the CAD groups contain), Chenchen (v1 semantics).**

### 3. Is generation switching to Group 1's scene, and when?

`benchmark/src/generation/semantic_contract_adapter.py` already resolves Group 1's authored
`semantic:class` into Factory `path_rules` and **verifies the derived rules reproduce the
authored attribute** before writing
(`group1_semantic_adapter_jwst_inspect_scene_v1_1.yaml`,
`verified_against_authored_attribute: true`).

So the bridge exists and is verified. If v0.2 generates through it, item 2 becomes moot,
`optical_telescope` disappears, and `benchmark/interface/class_alias_map.json` should be
**deleted rather than migrated**.

**This is the single highest-leverage answer of the five.** If the answer is "v0.2, yes",
the right move is to spend nothing further on the CAD taxonomy.

**Needs: Arturo, Crystal.**

### 4. The `unclassified_structure` fraction ceiling

The contract says this class is *"held below a declared fraction ceiling."* We need the
number, because it bounds how much of the vehicle is legitimately unlabelled and therefore
what a perception score can mean. A ceiling of 2% and a ceiling of 20% are different
benchmarks.

**Needs: Chenchen.**

### 5. `inspector_body` — the one class not in the hierarchy

16 of 17 classes are present; `inspector_body` is authored by the team rather than in the
NASA export. Every G2-06 number to date has no inspector in frame. If the inspector
arrives later, it changes the class balance and any earlier score becomes non-comparable.

**Needs: Chenchen — is it coming, and in which scene version?**

## How to freeze this — recommendation

**Freeze the structure and the resolved rows. Do not freeze the guesses.**

The four `UNRESOLVED` rows in item 2 are exactly where a wrong guess is worse than a gap:
after the freeze, correcting one is a versioned interface change announced at the
all-hands, whereas an entry that was never claimed can be filled in without ceremony. An
honest gap costs a follow-up; a wrong mapping costs a retraction plus every number
computed under it.

Concretely, three steps:

1. **Publish today** a Group-2-side artifact — `benchmark/interface/semantic_v1_group2.json` —
   pinning: the 9 `group2_mask` families with their v1 leaf ids; the CAD→v1 map with the
   nine clear rows populated and the four uncertain rows explicitly `"unresolved"`, each
   carrying an owner and a decision date; and the bar's class set stated in family terms.
   Version it `semantic_v1_group2.0.1` so a later fill-in increments rather than rewrites.
2. **Freeze names and ids, not thresholds.** `semantic_labels_v1.json` ids are already
   declared never-reused. Our side should freeze the same way: family names and their leaf
   membership are the interface; the mIoU floor is a knob and should stay one, so raising
   or lowering the bar never requires an interface change.
3. **Put items 3–5 on tomorrow's all-hands as three yes/no questions**, not as a discussion.
   Item 3 in particular determines whether any further CAD-taxonomy work happens at all,
   so it should be answered before the freeze rather than inside it.

**What I will not do:** migrate `class_alias_map.json` to v1 names. If item 3 lands as
"v0.2 uses Group 1's scene", that file should be deleted, and migrating it first would be
work done to be thrown away. Until then it stays as-is, marked provisional, consuming the
data we actually have.
