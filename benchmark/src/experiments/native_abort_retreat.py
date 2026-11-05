"""Measure a public abort maneuver from normal reset using the native scripted controller."""
import csv
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import time

from native_abort_observer import write


def run(environment, controller, output, monitor):
    from autonomous.evaluation.recorder import build_telemetry_row
    from autonomous.environment.task_rules import MANEUVER_RADIAL_SPEED_TOLERANCE_MPS, MANEUVER_CRUISE_SPEED_FRACTION

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = environment.mission_cfg
    seed = int(os.environ.get('G2_ABORT_SEED', '50'))
    steps = int(os.environ.get('G2_ABORT_PROBE_STEPS', str(cfg.episode_length_steps)))
    cadence = int(os.environ.get('G2_ABORT_PROGRESS_STEPS', '20'))
    if environment.num_envs != 1 or not 0 < steps <= cfg.episode_length_steps or cadence <= 0:
        raise ValueError('Abort experiment requires one native trajectory and a valid episode horizon')
    observation, _ = environment.reset(seed=seed)
    environment.set_abort_trigger_step(-1)
    controller.reset()
    write(output/'configuration.json', {'mission':asdict(cfg), 'seed':seed, 'steps':steps,
          'radial_speed_tolerance_mps':MANEUVER_RADIAL_SPEED_TOLERANCE_MPS,
          'cruise_speed_fraction':MANEUVER_CRUISE_SPEED_FRACTION,
          'controller_inputs':'Native navigation state; evaluator experiment, not camera-policy acceptance'})
    initial = environment.get_true_state()
    write(output/'initial-state.json', {name:getattr(initial,name).tolist() for name in
          ('position_m','quaternion_xyzw','linear_velocity_mps','angular_velocity_radps')})
    started = time.monotonic()
    request = None
    completed = None
    failure = None
    count = 0
    stopped = 'probe_horizon'
    temporary = output/'trajectory.csv.partial'
    print(f'Native abort experiment started seed={seed} steps={steps} inputs=native_navigation_state', flush=True)
    try:
        with temporary.open('x', newline='') as stream:
            writer = None
            for step in range(steps):
                state = environment.flight_state()
                if request is None and 'abort' in state['available_commands']:
                    response = environment.request_flight_command('abort', episode_id=state['episode_id'], abort_id=state['abort_id'])
                    request = {'step':step, 'state':state, 'response':response}
                    write(output/'request.json', request)
                    if not response['accepted']:
                        raise ValueError('Native abort eligibility changed at the command boundary')
                    print(f'Native abort accepted step={step} state={state}', flush=True)
                action = controller.act(**environment.get_controller_inputs(observation))
                observation, _, terminated, truncated, _ = environment.step(action)
                row = build_telemetry_row(environment.get_last_telemetry(), backend='isaac_physx')
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                count += 1
                if count % cadence == 0 or row['abort_completed_event'] or terminated.any() or truncated.any():
                    stream.flush()
                    monitor.check_budget()
                    write(output/'progress.json', {'steps':count, 'target':steps, 'phase':row['phase'], 'elapsed_s':time.monotonic()-started})
                    print(f'Native abort progress step={count} phase={row["phase"]} range_m={row["range_m"]} completed={row["abort_completed_event"]}', flush=True)
                if row['abort_completed_event']:
                    completed = {'step':count, 'phase':row['phase'], 'abort_id':row['abort_id']}
                    stopped = 'abort_completed'
                    break
                if bool(terminated.any()) or bool(truncated.any()):
                    stopped = row['termination_reason']
                    break
    except BaseException as error:
        failure = {'type':type(error).__name__, 'message':str(error)}
        raise
    finally:
        trajectory = output/'trajectory.csv'
        if temporary.exists():
            temporary.replace(trajectory)
        report = {'schema':'g2_native_abort_retreat_v1', 'steps':count, 'target_steps':steps,
                  'elapsed_s':time.monotonic()-started, 'request':request, 'completion':completed,
                  'stop_reason':stopped, 'failure':failure, 'flight_acceptance':False,
                  'trajectory_sha256':hashlib.sha256(trajectory.read_bytes()).hexdigest() if trajectory.exists() else None}
        write(output/'result.json', report)
    return report
