"""Lean closed-loop mission runner: numpy plant + UNCHANGED iteration-2 controller/PPO/actor/SCI/scoring.

  /root/isaacpy.sh -m oa.loop --arm truth --start final000 --out /root/runs/loop-truth-<tag> [--max-sim-s S]

Per 0.1 s tick (same order as resources/frozen-ppo-native-smoke-v1/runtime.py:258-294):
  advance plant with previous command (+ indexed disturbance) -> IMU sample
  [camera arm: 1 Hz FAST nav frame]  -> nav.estimate_step -> nav.command_step (original FullPublicNAVController)
  SCI request -> paused FAST SCI render -> ActorBelief.capture (U-Net gate) -> ledger commit; evaluator capture.
Arms: truth = oracle NavEstimate from plant state (truth_reference.py:93-119 semantics);
      camera = NavSource.estimate_step(now, imu, frame, tick) seam (plug your EKF in oa/navsource.py).
"""
import argparse, base64, collections, copy, json, math, sys, time, types
from pathlib import Path
import numpy as np
from oa import oldstack as S

S.setup_paths()
HOME = None


def plain(v):
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if isinstance(v, np.ndarray): return plain(v.tolist())
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def load_start(name):
    p = Path(name)
    if not p.exists(): p = Path('/root/v3/configs')/f'start-{name}-private-environment.json'
    env = json.loads(p.read_text()); k = env['native_constructor_kwargs']
    return dict(path=str(p), position=k['initial_position'], quaternion=k['initial_quaternion_wxyz'],
                imu_seed=env['original_IMU_seed'], noise_family=env['original_indexed_noise_seed'])


class TruthSource:
    """Explicit truth reference: zero-covariance NavEstimate from the plant (truth_reference.OraclePort)."""
    name = 'truth'
    def __init__(self, plant, epoch): self.plant = plant; self.epoch = epoch
    def estimate_step(self, now, imu, frame, tick):
        from navigation.estimate import NavEstimate
        from render.cached_raster import rotation
        row = self.plant.state()
        if abs(row['t_s']-now) > 1e-6: raise ValueError('oracle_current_time_required')
        return NavEstimate(np.asarray(row['actual_position_m']), rotation(row['actual_quaternion_wxyz']),
            np.asarray(row['velocity_m_s']), np.asarray(row['omega_world_rad_s']), np.zeros((6, 6)), np.zeros((3, 3)),
            now, now, now, 0., self.epoch, tick//10, True, 'explicit_truth_reference_not_vision', np.zeros((3, 3)))


class InjectedErrorSource(TruthSource):
    """Limits study (plan T5): truth + injected navigation error. Position error = a fixed hidden bias of
    bias_m along a random direction + a Gauss-Markov process (tau 30 s, sigma_m per axis); velocity error
    = Gauss-Markov (tau 10 s, sigma_m/20 per axis, the ratio seen in the camera arm). Attitude stays truth
    (star tracker). Reported covariance: report_m per axis (velocity report_m/20)."""
    name = 'injected'
    def __init__(self, plant, epoch, sigma_m, bias_m, report_m, seed):
        super().__init__(plant, epoch)
        self.rng = np.random.default_rng(seed); self.s = sigma_m; self.rep = report_m
        u = self.rng.normal(size=3); self.bias = bias_m*u/np.linalg.norm(u)
        self.e = self.rng.normal(0, sigma_m, 3); self.ev = self.rng.normal(0, sigma_m/20, 3)
    def estimate_step(self, now, imu, frame, tick):
        import dataclasses
        n = super().estimate_step(now, imu, frame, tick)
        a, av = math.exp(-0.1/30), math.exp(-0.1/10)
        self.e = a*self.e + math.sqrt(1-a*a)*self.rng.normal(0, self.s, 3)
        self.ev = av*self.ev + math.sqrt(1-av*av)*self.rng.normal(0, self.s/20, 3)
        P = np.zeros((6, 6)); P[:3, :3] = np.eye(3)*self.rep**2
        return dataclasses.replace(n, position_J_m=n.position_J_m+self.bias+self.e, velocity_J_mps=n.velocity_J_mps+self.ev,
                                   covariance_J=P, velocity_covariance_J=np.eye(3)*(self.rep/20)**2)


def generic_estimate_step(self, control_native_t_s, *, public_imu_packet, public_camera_packet):
    """FullPublicNAVController.estimate_step with consumer/translate replaced by self.nav_source.
    Keeps the original validity rules (nav_controller:63-66) and the lease/advance-token protocol."""
    from navigation.full_public_types_v1 import checked_tick
    self._live()
    if not self._command_done or (self.next_tick > 0 and not self._advance_issued): raise ValueError('one_estimate_then_command_then_one_physics_token_required')
    tick = self.next_tick; episode = checked_tick(tick, control_native_t_s, self.clock)
    self._advance_issued = False; self._command_done = False
    try:
        n = self.nav_source.estimate_step(control_native_t_s, public_imu_packet, public_camera_packet, tick)
        valid = n is not None and n.valid
        if self.initialized and not valid and not getattr(self, 'fail_soft', False): self.stop_reason = 'after_initialization_invalid_abort'
        if valid: self.initialized = True
        if not self.initialized and tick >= 100: self.stop_reason = 'initialization_deadline_10s_missed'
        self._lease = dict(tick=tick, now=control_native_t_s, episode=episode, n=n, snapshot={}, translation=dict(NavEstimate=n),
                           input_acceptance=dict(IMU=public_imu_packet is not None, CAMERA=public_camera_packet is not None))
        self.next_tick += 1; self.counts['control_states'] += 1; self.counts['physics_IMU_packets'] += tick != 0
        self.counts['NAV_slots'] += tick % 10 == 0
        return n
    except Exception:
        self.stop_reason = self.stop_reason or 'estimate_step_exception_no_retry'; raise


def build(args, plant, producer):
    global HOME
    from environment import Atlas
    from navigation.belief import ActorBelief
    from navigation.full_ppo_public_adapter_v1 import HOME as H, MISSION_SHA, PROTOCOL_SHA, CHECKPOINT_SHA
    from navigation.full_public_types_v1 import PublicAtlas, PublicBody
    from navigation.full_public_actor_port_v1 import PublicActorPort
    from navigation.full_public_nav_controller_v1 import FullPublicNAVController
    from navigation.full_public_runtime_seam_v1 import _VerifiedBinding
    from navigation.full_phase_command_v1 import full_command
    from navigation.execution import readiness, return_condition
    from control import shell_route
    HOME = H
    atlas = Atlas(S.ATLAS_DIR)
    tup = lambda rows: tuple(tuple(float(v) for v in r) for r in rows)
    catalog_sha = S.sha_file(S.CATALOG)
    patlas = PublicAtlas(tup(atlas.positions), tup(atlas.aims), tuple(float(v) for v in atlas.center), float(plant.safe_radius),
        atlas.config['flight']['capture_position_tolerance_m'], atlas.config['flight']['capture_speed_max_mps'],
        catalog_sha, S.sha_file(S.ATLAS_DIR/'config.json'))
    body = PublicBody(tuple(S.MOUNT_B), S.R_B_C, float(plant.mass), tup(plant.inertia))
    cfg = json.loads((S.CAMPAIGN/'runtime/image-config.json').read_bytes())
    actor = ActorBelief(atlas, H, cfg, body.mount_B_m, body.R_B_Cgl, unet=None, semantic_module=None,
                        readiness_recipe=S.FULL_READINESS, recipe_id=MISSION_SHA)
    port = PublicActorPort(actor); port.validate_public_inputs(patlas, body)
    fake = lambda s: S.sha_bytes(('oa-loop|'+s).encode())
    clock = dict(native_origin_t_s=0, epoch=0, manifest_sha256=fake('clock'))
    scope = dict(schema='full-PPO-public-provenance-v1', role='DEV', family_id=args.family_id, domain='classic', epoch=0,
                 clock_manifest_sha256=clock['manifest_sha256'], mission_sha256=MISSION_SHA, protocol_sha256=PROTOCOL_SHA,
                 checkpoint_sha256=CHECKPOINT_SHA, atlas_catalog_sha256=catalog_sha, source_manifest_sha256=fake('source'),
                 scenario_sha256=fake('scenario'), stream_sha256=fake('stream'))
    route = lambda *a: [tuple(float(v) for v in p) for p in shell_route(*a)]   # scalar boundary as runtime.py:224-227
    nav = FullPublicNAVController(public_scope=scope, clock=clock, atlas=patlas, body=body, consumer=None, translate=None,
        actor=port, policy_producer=producer, route_provider=route, command_function=full_command,
        readiness_function=readiness, return_function=return_condition, science_contract=S.SCIENCE_CONTRACT,
        source_consumer_sha256=fake('consumer-'+args.arm), _checked_ROOT_binding=_VerifiedBinding({'oa_loop': True}))
    nav.estimate_step = types.MethodType(generic_estimate_step, nav)
    return nav, actor, atlas, body


RETURN_ACTION, RULE_DECISIONS, RULE_T_S = 193, 120, 8400.


def with_return_rule(producer, emit):
    """Plan section 6 mission rule, all arms, declared in advance: from decision 120 or t = 8,400 s on,
    the scheduler commands RETURN (action 193). The PPO forward still runs; an override is logged."""
    def wrapped(observation_f32_LE, *, control_tick=None, nav_identity=None):
        out = producer(observation_f32_LE, control_tick=control_tick, nav_identity=nav_identity)
        k = producer.state['forwards'] - 1
        p = np.frombuffer(out['probabilities_f32_LE'], '<f4')
        if (k >= RULE_DECISIONS or control_tick/10 >= RULE_T_S) and int(np.argmax(p)) != RETURN_ACTION:
            emit('events', dict(t=control_tick/10, event='mission_rule_return', decision_index=k, ppo_action=int(np.argmax(p))))
            q = np.zeros_like(p); q[RETURN_ACTION] = 1; b = q.astype('<f4').tobytes()
            out = dict(probabilities_f32_LE=b, forward_receipt_sha256=S.sha_bytes(observation_f32_LE+b))
        return out
    wrapped.state = producer.state
    return wrapped


def with_obs_log(producer, emit):
    """--log-obs: write every PPO input (float32 little-endian, base64) before the forward. Logging only."""
    def wrapped(observation_f32_LE, *, control_tick=None, nav_identity=None):
        emit('observations', dict(control_tick=control_tick, forward=producer.state['forwards'],
                                  obs_f32_LE_b64=base64.b64encode(observation_f32_LE).decode()))
        return producer(observation_f32_LE, control_tick=control_tick, nav_identity=nav_identity)
    wrapped.state = producer.state
    return wrapped


def with_skip_rule(producer, emit, skip, last_view):
    """Optional (--skip-view-after-backoff, plan T3): a view the vehicle had to back off from is not dispatched
    again. If the PPO's top action is a skipped view, or a capture while the last view is skipped, the best other
    view or capture is dispatched; never RETURN (31 Oct: PT dev009 returned 1,700 s early when the override's
    best other action was RETURN), so the mission ends only by the PPO's own RETURN or the return rule. The PPO
    forward still runs; an override is logged. The return rule still wins."""
    def wrapped(observation_f32_LE, *, control_tick=None, nav_identity=None):
        out = producer(observation_f32_LE, control_tick=control_tick, nav_identity=nav_identity)
        if skip:
            p = np.frombuffer(out['probabilities_f32_LE'], '<f4').copy()
            bad = sorted(skip) + ([192] if last_view() in skip else [])
            a0 = int(np.argmax(p))
            if a0 in bad:
                p[bad + [RETURN_ACTION]] = -1; a = int(np.argmax(p))
                emit('events', dict(t=control_tick/10, event='skip_view_override', ppo_action=a0, dispatched=a, skipped=sorted(skip)))
                q = np.zeros_like(p); q[a] = 1; b = q.astype('<f4').tobytes()
                out = dict(probabilities_f32_LE=b, forward_receipt_sha256=S.sha_bytes(observation_f32_LE+b))
        return out
    wrapped.state = producer.state
    return wrapped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['truth', 'camera'], required=True)
    ap.add_argument('--start', default='final000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-sim-s', type=float, default=9000.)
    ap.add_argument('--family-id', default='oa-loop')
    ap.add_argument('--no-unet', action='store_true', help='skip U-Net semantic gate (RGB quality only)')
    ap.add_argument('--sci-profile', choices=['fixed2k', 'sun'], default='fixed2k', help='SCI illumination: fixed2k approximation of truth runs (default) or FAST scene sun only')
    ap.add_argument('--sci-gain', type=float, default=1.0)
    ap.add_argument('--nav-detector', default='/root/v3/data/detector.ts')
    ap.add_argument('--nav-landmarks', default='/root/v3/data/landmarks-v4.json')
    ap.add_argument('--floods', type=float, default=0.0, help='inspection floodlight intensity for nav frames (0 = off)')
    ap.add_argument('--flood-cone', type=float, default=35.0)
    ap.add_argument('--hold-max-s', type=float, default=60.0)
    ap.add_argument('--max-backoffs', type=int, default=2, help='back-offs before NAV_ABORT (1 before the 30 Oct clearance guard)')
    ap.add_argument('--guard-k', type=float, default=2.0, help='clearance guard: back off when est. clearance - k*sigma < keep-out + margin (0 = off)')
    ap.add_argument('--guard-margin', type=float, default=0.25)
    ap.add_argument('--goto', default=None, help='demo: fly to x,y,z (J frame) and hover there (oa/goto.py); not part of the study')
    ap.add_argument('--goto-aim', default=None, help='demo: camera aim point x,y,z while flying to/hovering at --goto (default: telescope centre)')
    ap.add_argument('--hover-s', type=float, default=120.0)
    ap.add_argument('--skip-view-after-backoff', action='store_true', help='after a back-off, abandon the view being flown to and ask the PPO again (plan T3)')
    ap.add_argument('--hold-aim', choices=('view', 'center'), default='view', help='camera aim in HOLD/BACKOFF: the current view (default) or the telescope centre')
    ap.add_argument('--nav-period', type=int, default=10, help='nav camera period in 0.1 s ticks (10 = 1 Hz, 20 = 0.5 Hz)')
    ap.add_argument('--nav-seed', type=int, default=0)
    ap.add_argument('--save-sci', action='store_true', help='write SCI PNGs')
    ap.add_argument('--traj-every', type=int, default=10, help='trajectory log period in ticks (1 = every 0.1 s)')
    ap.add_argument('--log-imu', action='store_true', help='also write imu.jsonl, every IMU sample (input of the L1 navigation replay; logging only)')
    ap.add_argument('--log-obs', action='store_true', help='also write observations.jsonl, every PPO input (input of the L2 decision replay; logging only)')
    ap.add_argument('--nav-renderer', choices=['fast', 'pt'], default='fast',
                    help='nav frames: fast = iteration-2 FAST raster (SharedRaster); pt = Isaac RTX PT128 (oa/pt_sensor.py, original PT arm)')
    ap.add_argument('--floods-pt', type=float, default=None,
                    help='PT nav floodlight intensity (Isaac units); default 1e8 if --floods > 0 else 0')
    ap.add_argument('--inject', default=None, help='truth arm limits study: "sigma_m,bias_m,report_m[,seed]"')
    args = ap.parse_args(argv)
    app = None
    if args.nav_renderer == 'pt':
        if args.arm != 'camera': raise SystemExit('--nav-renderer pt needs --arm camera')
        if args.floods_pt is None: args.floods_pt = 1e8 if args.floods > 0 else 0.0
        from oa.pt_sensor import start_app
        app = start_app()   # one headless SimulationApp, before the heavy imports (torch, pxr users)
    import torch
    torch.set_num_threads(4)
    from oa.plant import RigidPlant, integrate_wrench
    from evaluation.scenarios import disturbance
    from navigation.simulated_imu import SimulatedIMU
    from flights.scenario_adapter import add_indexed_sensor_noise
    from evaluation.capture import collect_capture
    from navigation.mission200_profile_v1 import digest
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    if args.save_sci: (out/'sci').mkdir()
    start = load_start(args.start)
    t_wall0 = time.time()
    plant = RigidPlant(S.O2, start['position'], start['quaternion'])
    imu_model = SimulatedIMU(start['imu_seed'])
    skip, holder = set(), {}
    producer = S.load_policy_producer('cpu')
    if args.skip_view_after_backoff:
        producer = with_skip_rule(producer, lambda k, r: emit(k, r), skip, lambda: holder['nav'].actor.last_view)
    producer = with_return_rule(producer, lambda k, r: emit(k, r))
    if args.log_obs:
        producer = with_obs_log(producer, lambda k, r: emit(k, r))
    nav, actor, atlas, body = build(args, plant, producer); holder['nav'] = nav
    geom = S.TargetGeometry()
    raster = S.SharedRaster(args.floods, args.flood_cone, args.sci_gain, args.sci_profile)   # one raster for nav + SCI
    pt = None
    if args.nav_renderer == 'pt':   # SCI stays on the FAST fixed2k raster in both arms
        from oa.pt_sensor import PTNavSensor
        t_pt0 = time.time()
        pt = PTNavSensor(app, out/'pt-stage', floods=args.floods_pt, flood_cone=args.flood_cone, log=lambda m: print('[pt] '+m, flush=True))
        pt.prime(plant.state())   # warm-up (black until the camera moves) at the initial pose
        pt.meta['startup_s'] = time.time()-t_pt0
        (out/'pt-stage'/'pt-meta.json').write_text(json.dumps(plain(pt.meta), indent=1))
    nav_wall = []
    if args.arm == 'truth' and args.inject:
        sg, b, rep, *seed = (float(x) for x in args.inject.split(','))
        nav.nav_source = InjectedErrorSource(plant, 0, sg, b, rep, int(seed[0]) if seed else 0)
    elif args.arm == 'truth': nav.nav_source = TruthSource(plant, 0)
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
    unet = None
    files = {k: open(out/f'{k}.jsonl', 'w') for k in ('trajectory', 'decisions', 'captures', 'events')
             + (('imu',) if args.log_imu else ()) + (('observations',) if args.log_obs else ())}
    def emit(k, row): files[k].write(json.dumps(plain(row), separators=(',', ':'))+'\n'); files[k].flush()
    meta = dict(arm=args.arm, start=start, argv=sys.argv, plant=dict(mass=plant.mass, com=plant.com, inertia=plant.inertia,
                angular_damping=plant.angular_damping, gyroscopic=plant.gyroscopic, safe_radius=plant.safe_radius),
                unet=not args.no_unet, nav=None if args.arm == 'truth' else dict(detector=args.nav_detector, detector_sha256=nav.nav_source.detector_sha, landmarks=args.nav_landmarks, floods=args.floods, flood_cone=args.flood_cone, hold_max_s=args.hold_max_s, max_backoffs=args.max_backoffs, guard_k=args.guard_k, guard_margin_m=args.guard_margin, hold_aim=args.hold_aim, goto=args.goto, goto_aim=args.goto_aim, hover_s=args.hover_s, skip_view_after_backoff=args.skip_view_after_backoff, n_eff=nav.nav_source.cfg.n_eff, sigma_acc=nav.nav_source.cfg.sigma_acc, use_star=True, track_consensus_min=nav.nav_source.nav.cfg.track_consensus_min, valid_sigma=nav.nav_source.nav.cfg.valid_sigma, lost_sigma=nav.nav_source.nav.cfg.lost_sigma, nav_period_ticks=args.nav_period), sci_profile=args.sci_profile, sci_gain=args.sci_gain, setup_wall_s=time.time()-t_wall0, torch=torch.__version__,
                nav_renderer=args.nav_renderer, **(dict(pt=pt.meta, floods_pt=args.floods_pt) if pt is not None else {}))
    (out/'config.json').write_text(json.dumps(plain(meta), indent=1))
    max_tick = min(90000, int(round(args.max_sim_s*10)))
    previous = None; history = collections.deque(maxlen=60); min_clear = plant.state()['clearance_lower_bound_m']
    history.append(plant.state()); stop = None; sci_wall = 0.; captures = []; t_loop0 = time.time(); acq = 0
    phase_counts = collections.Counter(); tick = 0; rule_time_forced = False; skip_pending = None
    gt = None
    if args.goto:
        from control import shell_route
        from navigation.full_phase_command_v1 import full_command
        from oa.goto import GoTo
        xyz = lambda v: [float(x) for x in v.split(',')]
        gt = GoTo(xyz(args.goto), xyz(args.goto_aim) if args.goto_aim else atlas.center, args.hover_s,
                  shell_route, atlas.center, plant.safe_radius, emit=lambda r: emit('events', r))
    try:
        for tick in range(max_tick+1):
            imu = None
            if tick:
                nav.assert_can_advance()
                before = plant.state(); noise = disturbance(start['noise_family'], tick)
                after = integrate_wrench(plant, previous, external_acceleration_J_mps2=noise['acceleration_world_mps2'])
                m = add_indexed_sensor_noise(imu_model.sample(before, after, tick, epoch=0), noise)
                imu = dict(t_s=m.t_s, available_t_s=m.available_t_s, sequence=m.sequence, epoch=m.epoch,
                           acceleration_B_mps2=np.asarray(m.acceleration_B_mps2).tolist(), omega_B_radps=np.asarray(m.omega_B_radps).tolist(),
                           covariance=np.asarray(m.covariance).tolist(), model_id=m.model_id)
                if args.log_imu: emit('imu', imu)
                st = {k: after[k] for k in ('t_s', 'actual_position_m', 'actual_quaternion_wxyz', 'velocity_m_s', 'omega_world_rad_s', 'clearance_lower_bound_m')}
                history.append(st); min_clear = min(min_clear, st['clearance_lower_bound_m'])
                if after['hard_events']:
                    stop = 'hard_event:'+','.join(after['hard_events']); emit('events', dict(tick=tick, event=stop, body=st)); break
            now = tick/10
            frame = None
            if args.arm == 'camera' and tick % args.nav_period == 0:
                t_nav0 = time.time()
                rgb_nav = pt.capture_at(plant.state()) if pt is not None else raster.nav(plant.state())
                nav_wall.append(time.time()-t_nav0)
                frame = dict(t_s=now, rgb=rgb_nav, K=S.NAV_K)
            n = nav.estimate_step(now, public_imu_packet=imu, public_camera_packet=frame)
            if tick >= RULE_T_S*10 and not rule_time_forced and nav.active is not None and nav.active['proposed_action_index'] != RETURN_ACTION:
                # Time half of the mission rule: a vehicle waiting at a view never asks for a decision, so ask now.
                nav.next_decision = True; rule_time_forced = True; emit('events', dict(t=now, event='mission_rule_time_decision_request'))
            o = nav.command_step()
            if args.arm == 'camera':
                ns = nav.nav_source.status(); mode = fs.update(now, n, plant.state()['clearance_lower_bound_m'], ns)
                if mode == 'ABORT':
                    stop = 'failsoft_ABORT_truth_clearance'; break
                if mode == 'NAV_ABORT':
                    stop = 'failsoft_NAV_ABORT_still_lost'; break
                if mode in ('HOLD', 'BACKOFF') and o['stop_reason'] is None:
                    o['selected_command'] = fs.command(n, nav.aim, body)
                if gt is not None and mode == 'NOMINAL' and o['stop_reason'] is None and n is not None and n.valid and tick >= 100:
                    cg, ph = gt.step(now, n)
                    o['selected_command'] = full_command(n, cg, gt.goal, gt.aim, body, phase='approach', active_action=0)
                    o['public_goal'] = dict(o['public_goal'], phase=ph, view_id=None, action_index=None)
                    if gt.done: o['stop_reason'] = 'hover_done'
                if args.skip_view_after_backoff:
                    a = None if nav.active is None else nav.active['proposed_action_index']
                    if mode == 'BACKOFF' and skip_pending is None and a is not None and a != RETURN_ACTION:
                        skip_pending = a if a < 192 else nav.actor.last_view
                    if mode == 'NOMINAL' and skip_pending is not None:
                        skip.add(skip_pending); nav.next_decision = True
                        emit('events', dict(t=now, event='skip_view', view=skip_pending)); skip_pending = None
            phase_counts[o['public_goal']['phase']] += 1
            if o['new_decision'] is not None:
                d = o['new_decision']; p = np.asarray(d['probabilities'])
                top = np.argsort(-p)[:3]
                emit('decisions', dict(decision_index=d['decision_index'], control_tick=d['control_tick'], action=d['proposed_action_index'],
                     kind=d['action_kind'], top3=[[int(i), float(p[i])] for i in top], observation_f32_sha256=d['observation_f32_sha256']))
            if tick % args.traj_every == 0 or o['SCI_request'] is not None or o['stop_reason'] is not None:
                s = plant.state(); c = o['selected_command']
                emit('trajectory', dict(tick=tick, t=now, p=s['actual_position_m'], q=s['actual_quaternion_wxyz'], v=s['velocity_m_s'],
                     w=s['omega_world_rad_s'], clear=s['clearance_lower_bound_m'], phase=o['public_goal']['phase'],
                     action=o['public_goal']['action_index'], view=o['public_goal']['view_id'], ready=o['original_readiness'].get('ready'),
                     F=None if c is None else c['force_world_n'], T=None if c is None else c['torque_world_nm'],
                     est_p=None if n is None else n.position_J_m, **(dict(nav_diag(n, s, nav.nav_source.status(), fs.mode), c_est=fs.c_est) if args.arm == 'camera' else {})))
            if o['SCI_request'] is not None:
                t0 = time.time(); req = o['SCI_request']; st = plant.state()
                rgb = raster.sci(st)
                rgb_sha = S.sha_bytes(rgb.tobytes(order='C')); png_sha = rgb_sha
                if args.save_sci:
                    from PIL import Image
                    pp = out/'sci'/f'{req["attempt_index"]:03d}.png'; Image.fromarray(rgb).save(pp, compress_level=1); png_sha = S.sha_file(pp)
                if unet is None and not args.no_unet:
                    unet = S.load_unet(); actor.unet, actor.semantic = unet
                acq_id = f'oa-loop:{acq}'; acq += 1
                receipt = actor.capture(rgb, nav._lease['n'], dict(S.SCIENCE_K), acq_id, png_sha, geom.rays)
                frame_receipt = dict(acquisition_id=acq_id, sim_time_s=now, rgb_sha256=rgb_sha, png_sha256=png_sha)
                ev = collect_capture(rgb, list(history), atlas, dict(S.SCIENCE_K), S.MOUNT_B, S.R_B_C, req['view_id'], now, 4.0,
                                     dict(position_m=.35, speed_mps=.01, pointing_rad=.03, angular_speed_radps=.01), geom.rays, frame_receipt)
                state_sha = digest(plain(st))
                evidence = dict(request_id=req['request_id'], acquisition_id=acq_id, capture_native_t_s=req['native_t_s'],
                    available_native_t_s=req['native_t_s'], width=2464, height=2056, PNG_sha256=png_sha, raw_RGB_sha256=rgb_sha,
                    acquisition_receipt_sha256=digest(frame_receipt), SCI_model_sha256=S.SCIENCE_CONTRACT['adapted_model_sha256'],
                    used_id_grid_sha256=rgb_sha, actor_commit_sha256=digest(plain(receipt['provenance'])),
                    science_contract_sha256=digest(S.SCIENCE_CONTRACT),
                    CPU_readback_durable=True, native_before_sha256=state_sha, native_after_sha256=state_sha)
                res = nav.commit_science(req['request_id'], success=True, evidence=evidence)
                if res['failure'] is not None: raise RuntimeError('commit failed: '+str(res['failure']))
                captures.append(ev); sci_wall += time.time()-t0
                r = receipt['receipt']
                emit('captures', dict(attempt_index=req['attempt_index'], control_tick=tick, t=now, view_id=req['view_id'],
                     decision_index=req['decision_index'], dwell_s=req['dwell_s'], actor_eligible=receipt['eligible_count'],
                     actor_accepted=receipt['accepted_count'], actor_new_geometric=r['geometric']['new_samples'],
                     actor_new_accepted=r['new_accepted_samples'], actor_geo_cov=r['geometric']['coverage_after'],
                     actor_acc_cov=r['accepted_coverage_after'], eval_dwell_s=ev['dwell_s'],
                     eval_visible=sum(x['visible'] for x in ev['samples']), eval_accepted=sum(x['visible'] and x['rgb_quality_accepted'] for x in ev['samples']),
                     eval_sampled_dwell_passed=ev['evaluator_evidence']['sampled_dwell_passed'], wall_s=time.time()-t0))
            if o['stop_reason'] is not None:
                stop = o['stop_reason']; break
            previous = copy.deepcopy(o['selected_command'])
            if tick and tick % 3000 == 0:
                el = time.time()-t_loop0
                print(f'tick {tick} t={now:.0f}s decisions={nav._decision_count} captures={len(captures)} wall={el:.0f}s ({el/now:.3f} s/sim-s)', flush=True)
        else:
            stop = 'max_sim_s_reached'
    except BaseException as exc:
        stop = f'exception:{type(exc).__name__}:{exc}'; emit('events', dict(tick=tick, event=stop))
        import traceback; traceback.print_exc()
    wall = time.time()-t_loop0
    if args.arm == 'camera': (out/'nav-events.json').write_text(json.dumps(plain(dict(navigator=nav.nav_source.nav.events, mode_ticks=fs.counts, clearance_guards=fs.guards))))
    final = plant.state()
    score = score_run(captures, final, min_clear, stop)
    result = dict(arm=args.arm, stop_reason=stop, sim_t_s=final['t_s'], ticks=tick, decisions=nav._decision_count,
                  SCI_commits=nav.science.state()['committed'], ppo_forwards=producer.state['forwards'],
                  wall_loop_s=wall, wall_per_sim_s=wall/max(final['t_s'], 1e-9), SCI_wall_s=sci_wall,
                  nav_renderer=args.nav_renderer, nav_frames=len(nav_wall), nav_render_wall_s=float(sum(nav_wall)),
                  nav_render_s_per_frame=float(np.mean(nav_wall)) if nav_wall else None,
                  phase_ticks=dict(phase_counts), mode_ticks=(fs.counts if args.arm == 'camera' else None), actor_geometric_coverage=dict(zip(atlas.component_ids, actor.state.coverage().tolist())),
                  actor_accepted_coverage=dict(zip(atlas.component_ids, actor.state.accepted_coverage().tolist())), score=score)
    (out/'score.json').write_text(json.dumps(plain(result), indent=1))
    (out/'decisions-final.json').write_text(json.dumps(plain([{k: d[k] for k in ('decision_index', 'control_tick', 'proposed_action_index')} for d in nav.decisions.export_decisions()])))
    for f in files.values(): f.close()
    print(json.dumps(plain({k: v for k, v in result.items() if k != 'score'}), indent=1)); print(json.dumps(plain(score), indent=1))
    if app is not None:
        sys.stdout.flush(); app.close()
    return 0


def nav_diag(n, s, st, mode):
    from render.cached_raster import rotation
    from oa.geom import rot_angle
    Rt = rotation(s['actual_quaternion_wxyz']); rec = st['rec'] or {}
    return dict(mode=mode, nav_valid=bool(n.valid), lost=st['lost'], pos_err=float(np.linalg.norm(n.position_J_m-np.asarray(s['actual_position_m']))),
                vel_err=float(np.linalg.norm(n.velocity_J_mps-np.asarray(s['velocity_m_s']))), att_err=float(rot_angle(n.R_J_B, Rt)),
                sig_pos=st['sig_pos'], sig_vel=st['sig_vel'], sig_att=st['sig_att'], since_update_s=st['since_update_s'],
                n_acc=rec.get('n_acc'), n_gated=rec.get('n_gated'), reloc=rec.get('reloc'))


def score_run(captures, final, min_clear, stop):
    """Evaluator: per-sample eligibility exactly as evaluation/scoring.py:180-188, unions via the
    unchanged scoring.component_coverage; HOME as scoring.py:150 (no contact monitor in numpy plant)."""
    from evaluation.scoring import validate_catalog, component_coverage
    protocol = json.loads((S.O2/'evaluation/protocol-full-v2-truth-warmup2.json').read_text())
    samples = validate_catalog(json.loads(S.CATALOG.read_text()))
    mission, quality = protocol['mission'], protocol['useful_sample']
    geometric, credited = set(), set()
    for c in captures:
        for e in c['samples']:
            row = samples[e['id']]
            if (row['external'] and row['component'] in mission['target_components'] and e['visible']
                    and e['incidence_cos'] >= quality['min_incidence_cos'] and e['gsd_m'] <= quality['max_gsd_m']
                    and c['dwell_s'] >= quality['min_dwell_s']):
                geometric.add(e['id'])
                if e['rgb_quality_accepted']: credited.add(e['id'])
    comps = component_coverage(samples, geometric, credited, mission['component_targets'])
    home_err = float(np.linalg.norm(np.subtract(final['actual_position_m'], HOME))); speed = float(np.linalg.norm(final['velocity_m_s']))
    safe = min_clear >= mission['minimum_clearance_m']
    returned = bool(safe and home_err <= mission['home_radius_m'] and speed <= mission['home_speed_max_mps'])
    met = all(v['targets_met'] for v in comps.values())
    return dict(components={k: dict(geometric_fraction=v['geometric_fraction'], accepted_fraction=v['accepted_proxy_fraction'],
                                    targets=v['targets'], targets_met=v['targets_met']) for k, v in comps.items()},
                all_targets_met=met, captures=len(captures),
                captures_dwell_passed=sum(c['evaluator_evidence']['sampled_dwell_passed'] for c in captures),
                home_error_m=home_err, end_speed_mps=speed, min_clearance_m=min_clear, safe_clearance=safe,
                returned_home=returned, voluntary_return=stop == 'voluntary_estimated_HOME_return',
                success=bool(returned and stop == 'voluntary_estimated_HOME_return' and met),
                contact_monitor='absent (numpy plant; clearance lower bound only)')


if __name__ == '__main__':
    sys.exit(main())
