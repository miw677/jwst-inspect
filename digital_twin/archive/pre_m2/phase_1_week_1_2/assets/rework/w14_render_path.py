#!/usr/bin/env python3
"""W14: put the generated Kit application back on the supported render path.

The hand-picked application started, enabled every extension it declared, held every asserted setting and
still could not produce a single pixel: every annotator read returned a zero-length buffer, which is what the
BRDF probe's own assertion caught. The cause is not a missing extension and not a setting. omni.replicator's
step waits for a render by watching the compute count of the synthetic-data post-process dispatcher, and in
the hand-picked application that node is driven by the main update loop instead of by a completed render: it
advances once per app.update() whether or not the GPU rendered anything, so the wait returns immediately and
the annotator is read before a frame exists. Four thousand updates in under four seconds, with the dispatcher
counting every one of them, is what that looks like from outside.

The fix is to stop hand-assembling the render path and inherit it. The application now depends on the stock
isaacsim.exp.base experience and adds to it: the extensions these steps use on top of the base, and the same
settings table as before, which is applied after the base's own and so still decides every value this run
asserts. The extension count goes up, which was never the point; the point was that the settings are pinned
and read back, and they still are.
"""
import re

BASE_KNOB = '''KIT_BASE_EXPERIENCE = knob("KIT_BASE_EXPERIENCE", "isaacsim.exp.base", source_note="the stock Isaac Sim experience the generated application derives from, named as an extension so Kit resolves it out of /isaac-sim/apps. Deriving is not a convenience: an application that lists the render extensions itself starts, enables them, holds every asserted setting and then returns a zero-length buffer from every annotator, because omni.replicator waits for a render by watching the synthetic-data post-process dispatcher and in a hand-assembled application that node is driven by the update loop rather than by a finished frame. Empty means the wait returned before the GPU had rendered anything. The base experience carries the render and synthetic-data wiring that makes the wait mean what it says")
'''

APP_STORY_OLD = '''# The application every contained Kit step starts from, and the contract each one verifies its own start against.
#
# Three of the extensions this list first named are deprecated in Isaac Sim 6.0, and their deprecation shim
# imports torch, which this container does not ship. Enabling one of them logs an error record and then ends the
# process with status zero and no report, which is why the physics step below had never written one. The supported
# replacements are named instead, and nothing in this run enables a deprecated Isaac extension.
#
# The stock experience (isaacsim.exp.base.python.kit) loads the whole Isaac Sim stack: manipulators, wheeled
# robots, motion generation, lidar and radar sensors, the editor UI and its menus. Nothing in Phase 1 renders,
# captures, validates or simulates through any of that, and four of those extensions were the ones failing to
# import on every startup of the previous run. The application below lists what these steps actually use.
#
# Fewer extensions must not mean different renders, so the settings are not left to whatever the reduced app
# defaults to. The table is the stock experience's own values for everything that reaches the renderer, the
# fabric scene delegate, the material warm-up or the stage's units and up axis; the file is generated from the
# table, and section 5.9's contract makes each contained step read the same settings back out of Carbonite after
# startup and fail on a disagreement. That is what turns "equivalent to the stock app" into a measurement.
KIT_APP_EXTENSIONS = ['''

APP_STORY_NEW = '''# The application every contained Kit step starts from, and the contract each one verifies its own start against.
#
# The application derives from the stock experience named by KIT_BASE_EXPERIENCE and adds to it. An earlier
# version of this cell listed the render path itself, on the reasoning that a smaller application is a smaller
# set of things that can go wrong. It was smaller and it did not work: it started, enabled all nineteen
# extensions it declared, held every asserted setting, and returned a zero-length buffer from every annotator
# read. omni.replicator's step decides a render has landed by watching the compute count of the synthetic-data
# post-process dispatcher; in the hand-assembled application that node advanced once per app.update() whether
# or not anything had been rendered, so the wait returned before the first frame existed and the read found
# nothing. Four thousand updates in 3.8 seconds, the dispatcher counting all four thousand, is the measurement
# that settled it, and no extension added to the hand-assembled list changed it. Deriving from the base
# experience fixes it because the base experience is where that wiring lives.
#
# Three of the extensions this list first named are deprecated in Isaac Sim 6.0, and their deprecation shim
# imports torch, which this container does not ship. Enabling one of them logs an error record and then ends the
# process with status zero and no report, which is why the physics step below had never written one. The supported
# replacements are named instead, and nothing in this run enables a deprecated Isaac extension.
#
# What the list below still decides is the extensions these steps use on top of the base, named rather than
# relied upon: an extension a step measures through is either in this list or the step is depending on whatever
# else happened to pull it in. What the settings table decides is every value that reaches the renderer, the
# fabric scene delegate, the material warm-up or the stage's units and up axis. Kit applies a dependency's
# settings before the depending application's, so every value here overrides the base experience's, and
# section 5.9's contract makes each contained step read the asserted ones back out of Carbonite after startup
# and fail on a disagreement. That is what makes "the stock render path, with these settings" a measurement
# rather than a hope.
KIT_APP_EXTENSIONS = ['''

DEP_OLD = '''kit_app_lines += [f'"{extension}" = {{}}  # {why}' for extension, why in KIT_APP_EXTENSIONS]'''

DEP_NEW = '''# The base experience is the first dependency because Kit applies a dependency's settings before the depending
# application's: everything the settings table below declares therefore overrides what the base experience set.
kit_app_lines += [f'"{KIT_BASE_EXPERIENCE}" = {{}}  # the stock experience this application derives its render and'
                  ' synthetic-data path from, rather than assembling one that starts but renders nothing']
kit_app_lines += [f'"{extension}" = {{}}  # {why}' for extension, why in KIT_APP_EXTENSIONS]'''

REQUIRED_ASSERT_OLD = '''_app_extension_names = {e for e, _ in KIT_APP_EXTENSIONS}
assert set(KIT_REQUIRED_LIST) <= _app_extension_names, \\
    f"required extension(s) the application does not depend on: {sorted(set(KIT_REQUIRED_LIST) - _app_extension_names)}; requiring an extension the app never asks for makes the step depend on whatever else happened to pull it in"'''

REQUIRED_ASSERT_NEW = '''_app_extension_names = {e for e, _ in KIT_APP_EXTENSIONS} | {KIT_BASE_EXPERIENCE}
assert set(KIT_REQUIRED_LIST) <= _app_extension_names, \\
    f"required extension(s) the application does not depend on: {sorted(set(KIT_REQUIRED_LIST) - _app_extension_names)}; requiring an extension the app never asks for makes the step depend on whatever else happened to pull it in"
assert KIT_BASE_EXPERIENCE in KIT_REQUIRED_LIST, \\
    (f"{KIT_BASE_EXPERIENCE} is what the application derives its render path from, so it belongs in "
     "KIT_REQUIRED_EXTENSIONS: a launch that resolved the file but not the base experience is the launch whose "
     "annotators return zero-length buffers, and that failure is silent everywhere except in the pixels")'''


def _knobs(nbk):
    """Name the base experience as a knob and retire the minimal-application filename from the knob notes."""
    nbk.sub('KIT_APP_VERSION = knob("KIT_APP_VERSION", "1.0.0", source_note="version of the generated dt_p1_minimal.kit experience.',
            'KIT_APP_VERSION = knob("KIT_APP_VERSION", "1.0.0", source_note="version of the generated dt_p1_phase1.kit experience.')
    nbk.sub('KIT_EXPERIENCE = knob("KIT_EXPERIENCE", "authored", source_note="authored starts every step from interface/dt_p1_minimal.kit,',
            'KIT_EXPERIENCE = knob("KIT_EXPERIENCE", "authored", source_note="authored starts every step from interface/dt_p1_phase1.kit,')
    index = nbk.find('KIT_EXPERIENCE = knob("KIT_EXPERIENCE", "authored"')
    source = nbk.nb.cells[index].source
    anchor = [line for line in source.splitlines() if line.startswith("KIT_EXPERIENCE = knob(")][0]
    nbk.edit_at(index, anchor + "\n", anchor + "\n" + BASE_KNOB)
    nbk.edit_at(
        index,
        'KIT_REQUIRED_EXTENSIONS = knob("KIT_REQUIRED_EXTENSIONS", "omni.hydra.rtx,omni.replicator.core,omni.syntheticdata,omni.usd,omni.warp.core,omni.kit.loop-isaac", source_note="extensions every contained step is verified to have enabled before it measures anything: the RTX delegate,',
        'KIT_REQUIRED_EXTENSIONS = knob("KIT_REQUIRED_EXTENSIONS", "isaacsim.exp.base,omni.hydra.rtx,omni.replicator.core,omni.syntheticdata,omni.usd,omni.warp.core,omni.kit.loop-isaac", source_note="extensions every contained step is verified to have enabled before it measures anything: the base experience whose render and synthetic-data wiring is the difference between an annotator that returns a frame and one that returns a zero-length buffer, the RTX delegate,')


def _app(nbk):
    """Derive the application from the base experience and rename the file it is written to."""
    nbk.sub(APP_STORY_OLD, APP_STORY_NEW)
    nbk.sub(DEP_OLD, DEP_NEW)
    nbk.sub(REQUIRED_ASSERT_OLD, REQUIRED_ASSERT_NEW)
    nbk.sub('kit_experience_authored = DIR_INTERFACE / "dt_p1_minimal.kit"',
            'kit_experience_authored = DIR_INTERFACE / "dt_p1_phase1.kit"')
    nbk.sub('''    f'description = "Minimal Isaac Sim application for the Phase 1 render, capture, validation and physics steps, generated by run {RUN_ID}"',''',
            '''    f'description = "Isaac Sim application for the Phase 1 render, capture, validation and physics steps: {KIT_BASE_EXPERIENCE} with the extensions and settings run {RUN_ID} declares"',''')
    nbk.sub('''                  note="minimal Kit application configuration: the extensions the render, capture, validation and physics steps use, and the stock experience's render-relevant settings")''',
            '''                  note=f"Kit application configuration: {KIT_BASE_EXPERIENCE} plus the extensions the render, capture, validation and physics steps use, with every render-relevant setting pinned and read back")''')
    nbk.sub('''    "run_id": RUN_ID, "generated_utc": utc_now(), "experience": KIT_EXPERIENCE_PATH,''',
            '''    "run_id": RUN_ID, "generated_utc": utc_now(), "experience": KIT_EXPERIENCE_PATH, "base_experience": KIT_BASE_EXPERIENCE,''')
    nbk.sub('''print(f"5.9 Kit application: {len(KIT_APP_EXTENSIONS)} extension dependencies against the stock experience's 122 "
      f"searched over {len(KIT_EXTENSION_FOLDER_LIST)} absolute container folder(s), "''',
            '''print(f"5.9 Kit application: {KIT_BASE_EXPERIENCE} plus {len(KIT_APP_EXTENSIONS)} named extension dependencies, "
      f"searched over {len(KIT_EXTENSION_FOLDER_LIST)} absolute container folder(s), "''')
    nbk.sub('''# out of Carbonite after startup and fails on a disagreement.",''',
            '''# out of Carbonite after startup and fails on a disagreement. The settings below are applied after the base",
    f"# experience {KIT_BASE_EXPERIENCE} has applied its own, so each one of them wins.",''')


def _script(nbk):
    """Record the base experience in every launch report, beside the file it was resolved from."""
    nbk.sub('''    report = {"tag": tag, "experience": CONTRACT["experience"], "experience_sha256": CONTRACT["experience_sha256"],''',
            '''    report = {"tag": tag, "experience": CONTRACT["experience"], "experience_sha256": CONTRACT["experience_sha256"],
              "base_experience": CONTRACT.get("base_experience", ""),''')


def _prose(nbk):
    """Follow the filename and the retired claim through the heading, the contents list and the evidence."""
    nbk.sub('the Kit application configuration every contained step started from (dt_p1_minimal.kit)',
            'the Kit application configuration every contained step started from (dt_p1_phase1.kit)')
    nbk.sub('"evidence": "reports/kit_start.json, interface/dt_p1_minimal.kit, interface/kit_contract.json',
            '"evidence": "reports/kit_start.json, interface/dt_p1_phase1.kit, interface/kit_contract.json')
    nbk.sub("  - [5.9 Minimal Kit Application & Startup Contract](#sec5-9)",
            "  - [5.9 Kit Application & Startup Contract](#sec5-9)")
    nbk.sub("## 5.9 Minimal Kit Application & Startup Contract",
            "## 5.9 Kit Application & Startup Contract")
    nbk.sub(
        "Task G1-06 support [environment control]. Every contained step starts Isaac Sim from one application "
        "configuration this run authors, rather than from the stock experience that loads the full robotics and "
        "editor stack. The extension list is what the render, capture, validation and physics steps use; the "
        "settings are the stock experience's own values for everything that reaches the renderer, the fabric scene "
        "delegate, MDL warm-up or the stage's units, so a smaller application cannot quietly become a different "
        "one. The file is generated from the declared table, and the contract written beside it makes each step "
        "read the asserted settings back out of Carbonite after startup and fail on a disagreement.",
        "Task G1-06 support [environment control]. Every contained step starts Isaac Sim from one application "
        "configuration this run authors: the stock base experience, plus the extensions these steps measure "
        "through, plus every render-relevant setting pinned. It derives rather than replaces because the version "
        "that replaced it did not work. That application listed the render path itself, started, enabled all "
        "nineteen extensions it declared and held every asserted setting, and returned a zero-length buffer from "
        "every annotator read: `omni.replicator` decides a render has landed by watching the synthetic-data "
        "post-process dispatcher, and in a hand-assembled application that node advances once per `app.update()` "
        "whether or not the GPU rendered anything, so the wait returned before the first frame existed. Four "
        "thousand updates in 3.8 seconds with the dispatcher counting all four thousand is what that looks like "
        "from outside, and no extension added to the hand-assembled list changed it. What the declared table still "
        "decides is every setting that reaches the renderer, the fabric scene delegate, MDL warm-up or the stage's "
        "units; Kit applies a dependency's settings before the depending application's, so each of them overrides "
        "the base experience's. The file is generated from that table, and the contract written beside it makes "
        "each step read the asserted settings back out of Carbonite after startup and fail on a disagreement.")


def apply(nbk):
    _knobs(nbk)
    _app(nbk)
    _script(nbk)
    _prose(nbk)
    for cell in nbk.nb.cells:
        assert not re.search(r"dt_p1_minimal", cell.source), \
            "a reference to the minimal application file survived: the application is no longer minimal and the name would misdescribe it"
