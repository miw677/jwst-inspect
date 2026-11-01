"""Option A mission with a targeted revisit phase (plan M2-M4).

  isaacpy.sh -m dmg.mission --arm camera --start dev000 --out runs/x --targets out/targets.json --chooser nearest \
      --labels damage_labels.csv --tris out/tris.npz [--floods 3e6 ...flight settings as oa.loop]

Same plant, controller, frozen coverage PPO, camera navigation, fail-soft rules and scoring as oa.loop (imported
unchanged). Additions: after the coverage PPO dispatches RETURN, dmg.revisit.RevisitPhase flies the chosen damage
targets on the estimate and then HOME; delta-v is integrated from the commanded force; score.json gains a
'revisit' block. FAST nav renderer only.
"""
import argparse
import collections
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

from oa import oldstack as S
from oa import loop as L

S.setup_paths()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['truth', 'camera'], required=True)
    ap.add_argument('--start', default='dev000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-sim-s', type=float, default=10800.)
    ap.add_argument('--family-id', default='oa-dmg')
    ap.add_argument('--no-unet', action='store_true')
    ap.add_argument('--sci-profile', choices=['fixed2k', 'sun'], default='fixed2k')
    ap.add_argument('--sci-gain', type=float, default=1.0)
    ap.add_argument('--nav-detector', default='/root/v3/data/detector-dr-v2.ts')
    ap.add_argument('--nav-landmarks', default='/root/v3/data/landmarks-v4.json')
    ap.add_argument('--floods', type=float, default=0.0)
    ap.add_argument('--flood-cone', type=float, default=35.0)
    ap.add_argument('--hold-max-s', type=float, default=60.0)
    ap.add_argument('--max-backoffs', type=int, default=2)
    ap.add_argument('--guard-k', type=float, default=2.0)
    ap.add_argument('--guard-margin', type=float, default=0.25)
    ap.add_argument('--hold-aim', choices=('view', 'center'), default='view')
    ap.add_argument('--nav-period', type=int, default=10)
    ap.add_argument('--nav-seed', type=int, default=0)
    ap.add_argument('--traj-every', type=int, default=10)
    # revisit
    ap.add_argument('--targets', required=True, help='targets.json (tools/plan_targets.py)')
    ap.add_argument('--labels', required=True, help='fault-pack damage_labels.csv (truth, scorer side only)')
    ap.add_argument('--tris', required=True, help='telescope triangles npz (tools/audit.py extract)')
    ap.add_argument('--chooser', default='nearest', help='nearest | threshold:<tau> | learned:<policy.pt>')
    ap.add_argument('--revisit-end-s', type=float, default=9600., help='no new revisit target after this time; then HOME')
    ap.add_argument('--no-revisit', action='store_true', help='S0 baseline: coverage mission only')
    ap.add_argument('--revisit-window-s', type=float, default=None, help='revisit time window from the revisit start (Stage 3: 1800)')
    ap.add_argument('--candidates', default=None, help='cue file (tools/cues.py): targets + decoys with cue scores; replaces --targets list')
    ap.add_argument('--revisit-at-s', type=float, default=None, help='debug/interleave: start revisits at this time even before RETURN')
    ap.add_argument('--cue-table', default=None, help='Stage 2 detector cue table (tools/detector.py): cues come from the coverage looks at RETURN')
    ap.add_argument('--inject-abort-s', type=float, default=None, help='test: retreat trigger at this time during the revisit phase')
    ap.add_argument('--cue-seed', type=int, default=0, help='detector-draw seed (combined with the start name)')
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(4)
    from oa.plant import RigidPlant, integrate_wrench
    from evaluation.scenarios import disturbance
    from navigation.simulated_imu import SimulatedIMU
    from flights.scenario_adapter import add_indexed_sensor_noise
    from evaluation.capture import collect_capture
    from navigation.mission200_profile_v1 import digest
    from navigation.full_phase_command_v1 import full_command
    from control import shell_route
    from dmg.scene import Occluder, load_sites
    from dmg.revisit import RevisitPhase
    from dmg import detect as D
    from dmg import choosers as C
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    start = L.load_start(args.start)
    plant = RigidPlant(S.O2, start['position'], start['quaternion'])
    imu_model = SimulatedIMU(start['imu_seed'])
    producer = L.with_return_rule(S.load_policy_producer('cpu'), lambda k, r: emit(k, r))
    nav, actor, atlas, body = L.build(args, plant, producer)
    geom = S.TargetGeometry()
    raster = S.SharedRaster(args.floods, args.flood_cone, args.sci_gain, args.sci_profile)
    if args.arm == 'truth':
        nav.nav_source = L.TruthSource(plant, 0)
    else:
        from oa.navsource import CameraNavSource
        from oa.flight_modes import FailSoft
        from render.cached_raster import rotation as _rot
        def _truth_R(): return _rot(plant.state()['actual_quaternion_wxyz'])
        def _truth0():
            s0 = plant.state(); return np.asarray(s0['actual_position_m']), np.asarray(s0['velocity_m_s']), _rot(s0['actual_quaternion_wxyz'])
        nav.nav_source = CameraNavSource(detector_path=args.nav_detector, landmarks_path=args.nav_landmarks,
                                         truth_attitude=_truth_R, init_truth=_truth0, seed=args.nav_seed)
        nav.fail_soft = True
        fs = FailSoft(atlas.center, hold_max_s=args.hold_max_s, emit=lambda r: emit('events', r), max_backoffs=args.max_backoffs,
                      shell_radius_m=plant.safe_radius-plant.minimum_clearance, guard_k=args.guard_k, guard_margin_m=args.guard_margin,
                      hold_aim=atlas.center if args.hold_aim == 'center' else None)
    files = {k: open(out/f'{k}.jsonl', 'w') for k in ('trajectory', 'decisions', 'captures', 'events')}
    def emit(k, row): files[k].write(json.dumps(L.plain(row), separators=(',', ':'))+'\n'); files[k].flush()
    targets = json.loads(Path(args.candidates or args.targets).read_text())
    if args.chooser.startswith('threshold:'):
        chooser = C.threshold(float(args.chooser.split(':', 1)[1]))
    elif args.chooser.startswith('learned:'):
        from dmg.policy import LearnedChooser
        chooser = LearnedChooser(args.chooser.split(':', 1)[1])
    else:
        chooser = C.CHOOSERS[args.chooser]
    tris = np.load(args.tris)['tris']
    cue_table = None if args.cue_table is None else D.load_table(args.cue_table); coverage_poses = []; stage2 = None
    rv = None if args.no_revisit else RevisitPhase(targets, chooser, load_sites(args.labels), Occluder(tris),
                                                   lambda *a: [tuple(float(v) for v in p) for p in shell_route(*a)], atlas.center,
                                                   plant.safe_radius, L.HOME, args.revisit_end_s,
                                                   lambda r: emit('events', dict(r, dv_revisit_mps=dv['revisit'])),
                                                   window_s=args.revisit_window_s)
    meta = dict(arm=args.arm, start=start, argv=sys.argv, targets=args.targets, candidates=args.candidates, chooser=args.chooser,
                revisit_end_s=args.revisit_end_s, revisit_window_s=args.revisit_window_s, cue_table=args.cue_table, cue_seed=args.cue_seed,
                no_revisit=args.no_revisit, nav=None if args.arm == 'truth' else dict(detector=args.nav_detector, detector_sha256=nav.nav_source.detector_sha,
                floods=args.floods, guard_k=args.guard_k, hold_aim=args.hold_aim, nav_period_ticks=args.nav_period))
    (out/'config.json').write_text(json.dumps(L.plain(meta), indent=1))
    max_tick = int(round(args.max_sim_s*10))
    previous = None; history = collections.deque(maxlen=60); min_clear = plant.state()['clearance_lower_bound_m']
    history.append(plant.state()); stop = None; captures = []; t_loop0 = time.time(); acq = 0; unet = None
    phase_counts = collections.Counter(); tick = 0; rule_time_forced = False; mode = 'NOMINAL'; last_mode = 'NOMINAL'
    dv = collections.Counter()
    try:
        for tick in range(max_tick+1):
            imu = None
            if tick:
                nav.assert_can_advance()
                before = plant.state(); noise = disturbance(start['noise_family'], tick)
                after = integrate_wrench(plant, previous, external_acceleration_J_mps2=noise['acceleration_world_mps2'])
                if previous is not None:
                    dv['revisit' if rv is not None and rv.started is not None else 'coverage'] += float(np.linalg.norm(previous['force_world_n']))/plant.mass*.1
                m = add_indexed_sensor_noise(imu_model.sample(before, after, tick, epoch=0), noise)
                imu = dict(t_s=m.t_s, available_t_s=m.available_t_s, sequence=m.sequence, epoch=m.epoch,
                           acceleration_B_mps2=np.asarray(m.acceleration_B_mps2).tolist(), omega_B_radps=np.asarray(m.omega_B_radps).tolist(),
                           covariance=np.asarray(m.covariance).tolist(), model_id=m.model_id)
                st = {k: after[k] for k in ('t_s', 'actual_position_m', 'actual_quaternion_wxyz', 'velocity_m_s', 'omega_world_rad_s', 'clearance_lower_bound_m')}
                history.append(st); min_clear = min(min_clear, st['clearance_lower_bound_m'])
                if after['hard_events']:
                    stop = 'hard_event:'+','.join(after['hard_events']); emit('events', dict(tick=tick, event=stop, body=st)); break
            now = tick/10
            if cue_table is not None and tick % 10 == 0 and (rv is None or rv.started is None):
                s_ = plant.state(); coverage_poses.append((np.asarray(s_['actual_position_m'], float), np.asarray(s_['actual_quaternion_wxyz'], float)))
            frame = None
            if args.arm == 'camera' and tick % args.nav_period == 0:
                frame = dict(t_s=now, rgb=raster.nav(plant.state()), K=S.NAV_K)
            n = nav.estimate_step(now, public_imu_packet=imu, public_camera_packet=frame)
            if tick >= L.RULE_T_S*10 and not rule_time_forced and nav.active is not None and nav.active['proposed_action_index'] != L.RETURN_ACTION:
                nav.next_decision = True; rule_time_forced = True; emit('events', dict(t=now, event='mission_rule_time_decision_request'))
            o = nav.command_step()
            sig = 0.0
            if args.arm == 'camera':
                ns = nav.nav_source.status(); sig = ns['sig_pos']; mode = fs.update(now, n, plant.state()['clearance_lower_bound_m'], ns)
                if mode == 'ABORT':
                    stop = 'failsoft_ABORT_truth_clearance'; break
                if mode == 'NAV_ABORT':
                    stop = 'failsoft_NAV_ABORT_still_lost'; break
                if mode in ('HOLD', 'BACKOFF') and o['stop_reason'] is None:
                    aim = rv.cur['aim'] if rv is not None and rv.cur is not None else nav.aim
                    o['selected_command'] = fs.command(n, aim, body)
                if rv is not None and mode == 'BACKOFF' and last_mode != 'BACKOFF' and rv.started is not None:
                    rv.interrupt(now)
                last_mode = mode
            in_revisit = rv is not None and (rv.started is not None or (nav.active is not None and nav.active['proposed_action_index'] == L.RETURN_ACTION)
                                             or (args.revisit_at_s is not None and now >= args.revisit_at_s))
            if in_revisit and mode == 'NOMINAL' and o['stop_reason'] is None and n is not None and n.valid and tick >= 100:
                if rv.started is None and cue_table is not None:      # Stage 2: detector cues from the coverage looks
                    geo = D.candidates_geometry(rv.targets, rv.sites, tris)
                    best, lwir = D.looks(coverage_poses, geo, rv.occ)
                    stage2 = D.draw(cue_table, geo, best, lwir, D.seed_for(args.start, args.cue_seed))
                    for t, c in zip(rv.targets, stage2):
                        t['cue'] = c['cue']
                    emit('events', dict(t=now, event='stage2_cues', poses=len(coverage_poses), cues=stage2))
                if args.inject_abort_s is not None and now >= args.inject_abort_s and rv.started is not None:
                    rv.abort(now, 'injected')
                cg, fg, aim, ph = rv.step(now, n, plant.state(), sig)
                o['selected_command'] = full_command(n, cg, fg, aim, body, phase='approach', active_action=0)
                o['public_goal'] = dict(o['public_goal'], phase=ph, view_id=None, action_index=None)
                if rv.done: o['stop_reason'] = 'revisit_home'
            phase_counts[o['public_goal']['phase']] += 1
            if o['new_decision'] is not None:
                d = o['new_decision']; p = np.asarray(d['probabilities']); top = np.argsort(-p)[:3]
                emit('decisions', dict(decision_index=d['decision_index'], control_tick=d['control_tick'], action=d['proposed_action_index'],
                     kind=d['action_kind'], top3=[[int(i), float(p[i])] for i in top]))
            if tick % args.traj_every == 0 or o['SCI_request'] is not None or o['stop_reason'] is not None:
                s = plant.state()
                emit('trajectory', dict(tick=tick, t=now, p=s['actual_position_m'], q=s['actual_quaternion_wxyz'], v=s['velocity_m_s'],
                     clear=s['clearance_lower_bound_m'], phase=o['public_goal']['phase'], action=o['public_goal']['action_index'],
                     view=o['public_goal']['view_id'], est_p=None if n is None else n.position_J_m,
                     **(dict(L.nav_diag(n, s, nav.nav_source.status(), fs.mode), c_est=fs.c_est) if args.arm == 'camera' else {})))
            if o['SCI_request'] is not None:
                req = o['SCI_request']; st = plant.state(); rgb = raster.sci(st)
                rgb_sha = S.sha_bytes(rgb.tobytes(order='C')); png_sha = rgb_sha
                if unet is None and not args.no_unet:
                    unet = S.load_unet(); actor.unet, actor.semantic = unet
                acq_id = f'oa-dmg:{acq}'; acq += 1
                receipt = actor.capture(rgb, nav._lease['n'], dict(S.SCIENCE_K), acq_id, png_sha, geom.rays)
                frame_receipt = dict(acquisition_id=acq_id, sim_time_s=now, rgb_sha256=rgb_sha, png_sha256=png_sha)
                ev = collect_capture(rgb, list(history), atlas, dict(S.SCIENCE_K), S.MOUNT_B, S.R_B_C, req['view_id'], now, 4.0,
                                     dict(position_m=.35, speed_mps=.01, pointing_rad=.03, angular_speed_radps=.01), geom.rays, frame_receipt)
                state_sha = digest(L.plain(st))
                evidence = dict(request_id=req['request_id'], acquisition_id=acq_id, capture_native_t_s=req['native_t_s'],
                    available_native_t_s=req['native_t_s'], width=2464, height=2056, PNG_sha256=png_sha, raw_RGB_sha256=rgb_sha,
                    acquisition_receipt_sha256=digest(frame_receipt), SCI_model_sha256=S.SCIENCE_CONTRACT['adapted_model_sha256'],
                    used_id_grid_sha256=rgb_sha, actor_commit_sha256=digest(L.plain(receipt['provenance'])),
                    science_contract_sha256=digest(S.SCIENCE_CONTRACT),
                    CPU_readback_durable=True, native_before_sha256=state_sha, native_after_sha256=state_sha)
                res = nav.commit_science(req['request_id'], success=True, evidence=evidence)
                if res['failure'] is not None: raise RuntimeError('commit failed: '+str(res['failure']))
                captures.append(ev)
                emit('captures', dict(attempt_index=req['attempt_index'], control_tick=tick, t=now, view_id=req['view_id'],
                     decision_index=req['decision_index'], eval_sampled_dwell_passed=ev['evaluator_evidence']['sampled_dwell_passed']))
            if o['stop_reason'] is not None:
                stop = o['stop_reason']; break
            previous = copy.deepcopy(o['selected_command'])
            if tick and tick % 3000 == 0:
                el = time.time()-t_loop0
                print(f'tick {tick} t={now:.0f}s decisions={nav._decision_count} captures={len(captures)} '
                      f'revisits={0 if rv is None else len(rv.results)} wall={el:.0f}s', flush=True)
        else:
            stop = 'max_sim_s_reached'
    except BaseException as exc:
        stop = f'exception:{type(exc).__name__}:{exc}'; emit('events', dict(tick=tick, event=stop))
        import traceback; traceback.print_exc()
    final = plant.state()
    score = L.score_run(captures, final, min_clear, stop)
    rres = [] if rv is None else rv.results
    confirmed = sorted({r['key'] for r in rres if r.get('outcome') == 'confirmed'} | {k for r in rres for k in r.get('incidental', [])})
    result = dict(arm=args.arm, stop_reason=stop, sim_t_s=final['t_s'], decisions=nav._decision_count, wall_loop_s=time.time()-t_loop0,
                  phase_ticks=dict(phase_counts), mode_ticks=(fs.counts if args.arm == 'camera' else None),
                  delta_v_mps=dict(dv), score=score,
                  revisit=dict(started_s=None if rv is None else rv.started, targets=len(targets), attempted=len(rres),
                               confirmed_targets=sorted(r['key'] for r in rres if r.get('outcome') == 'confirmed'),
                               confirmed_any=confirmed, results=rres, stage2_cues=stage2))
    (out/'score.json').write_text(json.dumps(L.plain(result), indent=1))
    for f in files.values(): f.close()
    print(json.dumps(L.plain({k: v for k, v in result.items() if k not in ('score', 'revisit')}), indent=1))
    print(json.dumps(L.plain(dict(score=score, revisit={k: v for k, v in result['revisit'].items() if k != 'results'})), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
