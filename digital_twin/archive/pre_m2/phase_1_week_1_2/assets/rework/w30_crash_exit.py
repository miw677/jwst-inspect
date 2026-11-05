#!/usr/bin/env python3
"""W30: a crashed contained step took eleven minutes to stop being a running step.

Measured on the run that hit a GPU fault inside the BRDF probe. The renderer faulted at 126s. The crash reporter
then tried to write a dump into the container's read-only image and logged that it could not. The hang detector
fired 120s later and tried to raise a zenity dialog, in a container that has no zenity and no display. The
process was still wedged eleven minutes after the fault, holding eight slices of the shared card, and what
finally ended it was the harness stall window rather than anything inside.

Neither piece of machinery can do its job here. A dump it cannot write is not a diagnostic, and a dialog asking
a human whether to keep waiting has no human to ask. Both are off now. The hang detector itself stays on at the
stock window: it was the one part of that sequence doing something useful, reporting a genuinely wedged process,
and the window is not what made the wedge expensive.

The evidence a crash leaves is unaffected: the fault, its pagefault address and the allocation failures under it
are ordinary Kit log records, which each step already captures into its launch journal.
"""
SETTINGS_OLD = '''    {"key": "app.hangDetector.timeout", "value": 120, "asserted": False, "why": "the stock timeout; a cold shader compile on this asset runs long but not this long"},'''

SETTINGS_NEW = '''    {"key": "app.hangDetector.timeout", "value": 120, "asserted": False, "why": "the stock timeout; a cold shader compile on this asset runs long but not this long"},
    {"key": "app.hangDetector.showDialog", "value": False, "asserted": False, "why": "the stock hang detector raises a zenity dialog asking whether to terminate. There is no display and no zenity in this container, and the launch that hit a GPU fault spent its hang window on that question before failing to ask it"},
    {"key": "crashreporter.enabled", "value": False, "asserted": False, "why": "off. The crash reporter writes its dump inside the container image, which is read only, so the one launch that faulted logged that it could not write the dump and then held the card for eleven more minutes. A dump that cannot be written is not a diagnostic, and the fault, its pagefault address and the allocations under it are ordinary Kit log records the launch journal already keeps"},
    {"key": "crashreporter.gatherUserStory", "value": False, "asserted": False, "why": "the interactive half of the crash reporter, which prompts for a description of what was being done when the process died; the same absent human as the hang dialog above"},'''


def apply(nbk):
    nbk.sub(SETTINGS_OLD, SETTINGS_NEW)
