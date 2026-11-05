"""w53: the diagnostic's device scope is set inside its own step, where srun cannot put it back.

The notebook already knew about this. It builds the diagnostic's environment by removing CUDA_VISIBLE_DEVICES,
with a comment saying the tool announces that it ignores the variable, and it asserts on the tool's warning
rather than letting it pass as a log line. Both of those are right and neither worked, because the diagnostic
runs as its own Slurm step and `srun` sets CUDA_VISIBLE_DEVICES in the step it launches from the job's GRES
allocation. The variable was removed from the parent environment and put back by the launcher one process
later, so `dcgmi` saw it, said it was ignoring it, and the assertion fired on the run's own scheduler.

Removing it has to happen inside the step, which is where the container steps in this notebook already do it:
`gpu_step_cmd` unsets a list of inherited variables in the shell it starts. The diagnostic gets the same
treatment for the same reason.

What keeps this safe is unchanged and is not the variable. `--gpuList` carries DCGM ids resolved from the UUIDs
of the cards this job actually holds, and the assertion still turns any complaint from the tool about its own
scoping into a failure. The administrative card is not in that list and cannot enter it.
"""

CMD_OLD = '''    inner = ["dcgmi", "diag", "-r", str(DCGM_DIAG_LEVEL), "--gpuList", str(dcgm_id)]
    if not DCGM_SEPARATE_STEP:
        return inner
    resources = ["--overlap", "--exact"] if SLURM_PARENT_JOB else ["-p", SLURM_STEP_PARTITION, f"--qos={SLURM_STEP_QOS}", f"--gres={STANDALONE_GRES}"]
    return ["srun", *resources, "--ntasks=1", "--cpus-per-task=2", "--mem=8G", "--time", VALIDATOR_TIME_LIMIT, *inner]'''
CMD_NEW = '''    inner = ["dcgmi", "diag", "-r", str(DCGM_DIAG_LEVEL), "--gpuList", str(dcgm_id)]
    if not DCGM_SEPARATE_STEP:
        return inner
    resources = ["--overlap", "--exact"] if SLURM_PARENT_JOB else ["-p", SLURM_STEP_PARTITION, f"--qos={SLURM_STEP_QOS}", f"--gres={STANDALONE_GRES}"]
    # Unset inside the step rather than in the environment handed to srun. srun writes CUDA_VISIBLE_DEVICES into
    # the step it launches from the job's own allocation, so a variable removed from the parent is back one
    # process later and the tool sees it: the caller below builds an environment without it, the launcher
    # restores it, dcgmi announces that it is ignoring it, and the assertion fires on the run's own scheduler.
    # The container steps of this notebook unset their inherited variables the same way, in the shell they start.
    return ["srun", *resources, "--ntasks=1", "--cpus-per-task=2", "--mem=8G", "--time", VALIDATOR_TIME_LIMIT,
            "bash", "-c", "unset CUDA_VISIBLE_DEVICES; exec " + " ".join(shlex.quote(a) for a in inner)]'''

IMPORT_OLD = '''import subprocess                                  # jwst-gui doctor and render baseline invocations'''
IMPORT_NEW = '''import shlex                                       # quoting the diagnostic's argv for the shell that unsets its inherited device scope
import subprocess                                  # jwst-gui doctor and render baseline invocations'''


def apply(nbk):
    nbk.sub(IMPORT_OLD, IMPORT_NEW)
    nbk.sub(CMD_OLD, CMD_NEW)
