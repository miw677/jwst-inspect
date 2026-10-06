"""Group 3 qualification: run the team's acceptance recipe on one checkout and compare it with the baseline.

Read in order: recipe (what is flown), baseline (what it is compared with), runs (how a flight is read and
judged), slurm (how jobs are built, submitted and awaited), cli_check (Haibin's CLI driven as a user would),
report (the status file and summary). The launcher ``launchers.run_qualify`` strings them together.

Everything here runs on the workstation under the member's own account; GPU work only through Slurm.
"""
