"""A capture lane's label is not always a number, so the device it renders on is not found by indexing with it.

`run_capture_lane` takes `lane_idx` and uses it six times: to name the shader cache, the timings file, the progress
key, the log lines and the launch label. Five of those are string interpolation, and a name works as well as a
number in all of them, which is why the factorial study calls it as `run_capture_lane("factorial", ...)` and the
resume drill calls it as `run_capture_lane(0, ...)`.

The sixth use started when `w76` made every workload name its card by UUID. This lane was the one GPU launch that
had never named its device, so the fix added `RUN_GPUS[lane_idx % len(RUN_GPUS)]["uuid"]` to the command it builds,
and with a name in that slot `"factorial" % 1` is string formatting with no arguments to convert. The factorial
study has raised `TypeError: not all arguments converted during string formatting` ever since, before launching
anything. The reviewed run 20260809T191423Z completed that study, and its `factorial_*` output directories are
still on disk, so this is a defect introduced after it rather than one it tolerated.

Found by the dry execution in job 2969, which is the only thing in this project that runs every cell body without
needing a GPU for hours. Nothing static could have found it: the expression is well-formed and the type that breaks
it arrives from a caller nine cells away.

A named lane is a single-lane study and renders on the run's first device, which is the device a single-lane study
was always going to use. The lane number keeps indexing, because with two lanes the second one has to be the second
card or the two lanes are one lane.
"""
from __future__ import annotations

from nbedit import Notebook

LANE_CELL = "def run_capture_lane(lane_idx, lane_jobs, resume=None, timings_name=None, timeout_s=None, proc_holder=None):"


def _the_device_is_chosen_before_the_command_is_built(nb: Notebook) -> None:
    nb.sub(
        '        "bash", "-c", f\'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV '
        'MPLBACKEND MPLCONFIGDIR; export CUDA_VISIBLE_DEVICES={RUN_GPUS[lane_idx % len(RUN_GPUS)]["uuid"]}; '
        'export DT_P1_KIT_CONTRACT="{KIT_CONTRACT_PATH}"; /isaac-sim/python.sh "{capture_script_path}"\',\n',
        '        "bash", "-c", f\'unset CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH LD_LIBRARY_PATH VIRTUAL_ENV '
        'MPLBACKEND MPLCONFIGDIR; export CUDA_VISIBLE_DEVICES={lane_device}; '
        'export DT_P1_KIT_CONTRACT="{KIT_CONTRACT_PATH}"; /isaac-sim/python.sh "{capture_script_path}"\',\n',
        cell=LANE_CELL,
    )
    nb.sub(
        '    lane_mounts = render_mounts(kit_cache(f"capture_lane{lane_idx}"))\n',
        '    lane_mounts = render_mounts(kit_cache(f"capture_lane{lane_idx}"))\n'
        "    # lane_idx labels the lane, and every other use of it here interpolates it into a name: the device lanes\n"
        "    # pass a number and the single-lane studies pass a word, which is why the factorial study passes\n"
        '    # "factorial". Only the device lookup read it as an index, and a word in that slot is string formatting\n'
        "    # with nothing to format. A named lane is one lane and renders on the run's first card; a numbered lane\n"
        "    # keeps indexing, because with two lanes the second one has to be the second card.\n"
        "    lane_device = RUN_GPUS[lane_idx % len(RUN_GPUS)][\"uuid\"] if isinstance(lane_idx, int) else RUN_GPUS[0][\"uuid\"]\n",
        cell=LANE_CELL,
    )


def apply(nb: Notebook) -> None:
    _the_device_is_chosen_before_the_command_is_built(nb)
