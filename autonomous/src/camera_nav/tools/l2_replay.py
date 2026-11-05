"""L2 decision replay (plan Revision 2): at every PPO decision of a FINAL truth-arm mission, what would the frozen
PPO have proposed with each arm's L1 navigation-replay estimate in place of truth?

Re-flies the truth mission (oa.loop --arm truth, deterministic; checked against the recorded decisions) with two
read-only hooks:
  * TruthSource.estimate_step: keeps the current truth estimate (template for the counterfactual estimates);
  * PublicActorPort.observation_f32_LE: at each decision, for every replay, copies the actor belief, syncs the
    copy with that replay's estimate (the latest L1 frame at or before the decision, built as
    oa.navsource.CameraNavSource builds it) and runs a separate copy of the frozen PPO on its observation.
The flown mission itself only ever sees truth. Flight uses a 1 Hz camera and propagates between frames; here the
estimate is the one at the latest L1 frame (every 5 s), a declared approximation.
An invalid estimate (lost, or position sigma > 0.25 m) gives no proposal, as in flight, where the vehicle holds instead
of deciding: it counts in invalid_estimate, not in changed_vs_truth; in the arm-vs-arm pairs, no proposal differs from
any proposal.

Usage: /root/isaacpy.sh tools/l2_replay.py <truth_run_dir> <out_dir> --start finalNNN NAME=<l1_replay_dir> ...
Writes out_dir/l2.jsonl (one row per decision) and out_dir/summary.json; the re-flown mission goes to out_dir/fly.
"""
import argparse
import copy
import copyreg
import dataclasses
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import oa.loop as loop  # noqa: E402  (sets up the old-stack paths)
from oa import oldstack as S  # noqa: E402
from oa.geom import quat_to_R  # noqa: E402

# The actor belief holds module references; a deep copy must share them, not copy them.
copyreg.pickle(types.ModuleType, lambda m: (importlib.import_module, (m.__name__,)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--start", required=True)
    ap.add_argument("replays", nargs="+", help="NAME=<tools/l1_replay.py out_dir>")
    a = ap.parse_args()
    from navigation.full_public_actor_port_v1 import PublicActorPort
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    reps = {}
    for spec in a.replays:
        name, d = spec.split("=", 1)
        rows = [json.loads(l) for l in open(Path(d) / "rows.jsonl")]
        reps[name] = (np.array([r["t"] for r in rows]), rows)
    ppo = S.load_policy_producer("cpu")   # separate instance: never feeds the flown mission
    truth = {}
    est_step = loop.TruthSource.estimate_step

    def keep_truth(self, now, imu, frame, tick):
        n = est_step(self, now, imu, frame, tick); truth["n"] = n; return n
    loop.TruthSource.estimate_step = keep_truth

    obs_fn = PublicActorPort.observation_f32_LE
    rows_out = []

    def counterfactual(port):
        raw = obs_fn(port)
        n = truth["n"]; t = float(n.control_t_s)
        p0 = np.frombuffer(ppo(raw)["probabilities_f32_LE"], "<f4")
        row = dict(t=t, truth_action=int(np.argmax(p0)), arms={})
        belief = port._PublicActorPort__belief
        for name, (ts, rr) in reps.items():
            i = int(np.searchsorted(ts, t + 1e-6)) - 1
            if i < 0:
                row["arms"][name] = None; continue
            r = rr[i]; s = float(np.sqrt(np.trace(np.asarray(r["est_cov6"])[0:3, 0:3]) / 3))
            alt = dataclasses.replace(n, position_J_m=np.asarray(r["est_p"]), R_J_B=quat_to_R([*r["est_q_wxyz"][1:], r["est_q_wxyz"][0]]),
                                      velocity_J_mps=np.asarray(r["est_v"]), covariance_J=np.asarray(r["est_cov6"]),
                                      velocity_covariance_J=np.asarray(r["est_vcov"]), valid=bool(not r["est_lost"] and r["sig_pos"] <= 0.25))
            row["arms"][name] = dict(action=None, frame_t=r["t"], valid=alt.valid, pos_err=r["pos_err"], sig_rms=s)
            if not alt.valid:   # flight makes no decision on an invalid estimate (it holds), so there is no proposal
                continue
            try:   # nothing raised here may reach the flown mission
                b = copy.deepcopy(belief); b.sync(alt)
                p = np.frombuffer(ppo(b.state.observation().astype("<f4").tobytes())["probabilities_f32_LE"], "<f4")
                row["arms"][name]["action"] = int(np.argmax(p))
            except Exception as e:
                row["arms"][name]["error"] = repr(e)
        rows_out.append(row)
        return raw
    PublicActorPort.observation_f32_LE = counterfactual
    loop.main(["--arm", "truth", "--start", a.start, "--out", str(out / "fly")])

    rec = [json.loads(l) for l in open(Path(a.run) / "decisions.jsonl")]
    fly = [json.loads(l) for l in open(out / "fly" / "decisions.jsonl")]
    same = [r["action"] for r in rec] == [r["action"] for r in fly]
    with open(out / "l2.jsonl", "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    summ = dict(start=a.start, decisions=len(rows_out), refly_matches_recorded=same, arms={})
    for name in reps:
        ok = [r for r in rows_out if r["arms"][name] is not None]
        prop = [r for r in ok if r["arms"][name]["action"] is not None]
        summ["arms"][name] = dict(decisions=len(ok), changed_vs_truth=sum(r["arms"][name]["action"] != r["truth_action"] for r in prop),
                                  invalid_estimate=sum(not r["arms"][name]["valid"] for r in ok),
                                  errors=sum("error" in r["arms"][name] for r in ok))
    names = sorted(reps)
    summ["pairs"] = {f"{x}|{y}": sum(r["arms"][x]["action"] != r["arms"][y]["action"] for r in rows_out
                                     if r["arms"][x] is not None and r["arms"][y] is not None)
                     for i, x in enumerate(names) for y in names[i + 1:]}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
