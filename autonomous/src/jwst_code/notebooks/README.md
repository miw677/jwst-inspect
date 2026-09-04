# Notebooks

This directory contains presentation, trajectory plots, result review, and
reproducible analysis.

`scripted_baseline_walkthrough.py` is the Jupytext percent-format source of the
runnable notebook. `scripted_baseline_walkthrough.ipynb` is generated from that
source with the workstation's `jwst-nb` helper. The walkthrough reads the raw
Simple and Group 1 CSV/JSON evidence from the 2026-09-03 run and calls the real
mission, controller, NBV, and evaluation modules. It does not duplicate their
formulas in notebook helper functions.

The pinned analysis dependencies are listed in `requirements.txt`. On the
workstation, use the existing `jwst-base` environment rather than installing a
second Torch or CUDA stack.

Runtime behavior, mission rules, controller algorithms, and metric formulas
must remain in the Python modules so Headless, WebRTC, tests, and future PPO/BC
runs share the same implementation.
