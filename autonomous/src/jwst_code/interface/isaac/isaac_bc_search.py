"""BC numerical flights: tensor controller/task/survey and native PhysX in one GPU scene.

The optimizer and ordinary flights retain their existing entrypoints. Each row has independent
parameters, seeds, maneuver clocks and outputs; no coroutine or per-flight CPU task loop is used.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import traceback


def _create_environment(cfg, args_list, viewpoint_table=None):
    """Reuse scene/rigid-body assembly; add native monitors to every clone before PhysX initializes.

    A viewpoint table (cases flying exported viewpoint goals) is verified against the loaded scene, and its
    camera mount enables the core's batched viewpoint goals.
    """
    from interface.isaac.isaac_physx_bridge import IsaacInspectionEnv
    from interface.isaac.isaac_contact_monitor import InspectorContactMonitor
    from interface.isaac.bc_search_runner import validate_batch_capabilities

    class SearchPhysicsEnvironment(IsaacInspectionEnv):
        def _create_task(self, visual_target_relative_m):
            from dataclasses import replace
            from autonomous.environment.definitions import ScriptedControllerConfig
            from autonomous.environment.inspection_environment import InspectionEnvironment
            from autonomous.environment.parameter_settings import (
                BatchedFlightConfig, MISSION_PARAMETER_NAMES, build_scripted_config, experiment_mission,
            )

            self.search_missions = [replace(experiment_mission(self.mission_cfg, args.experiment_plan),
                                            episode_length_steps=args.max_steps) for args in args_list]
            for args, mission in zip(args_list, self.search_missions):
                validate_batch_capabilities(args.resolved_run_config, mission=mission)
            self.search_policies = [build_scripted_config(mission,
                ScriptedControllerConfig(**args.resolved_run_config["scripted"]), args.experiment_plan)
                for mission, args in zip(self.search_missions, args_list)]
            runtime = BatchedFlightConfig(self.search_missions, (*MISSION_PARAMETER_NAMES,
                "maneuver_cruise_speed_mps", "angular_braking_angle_rad", "episode_length_steps"), self.device)
            camera = None
            if viewpoint_table is not None:
                from interface.group1.viewpoint_table import verify_viewpoint_table

                verify_viewpoint_table(viewpoint_table, survey_geometry=self._loaded_scene.survey_geometry,
                                       standoff_m=self.mission_cfg.standoff_m)
                camera = viewpoint_table["camera"]
            return InspectionEnvironment(self.mission_cfg, self.num_envs, self.device,
                visual_target_relative_m=visual_target_relative_m, survey_geometry=self._loaded_scene.survey_geometry,
                runtime_config=runtime, tensor_survey=True, viewpoint_camera=camera)

        def _setup_scene(self):
            """Install each cloned body's contact report before solver initialization."""
            super()._setup_scene()
            if self.num_envs == 1:
                self.search_monitors = [self._contact_monitor]
            else:
                import omni.usd

                context = omni.usd.get_context()
                self.search_monitors = [InspectorContactMonitor(
                    context.get_stage(), self._loaded_scene.inspector_prim.replace('/env_0/', f'/env_{index}/'),
                    stage_id=context.get_stage_id()) for index in range(self.num_envs)]

        def close(self):
            """Release extra subscriptions before closing the shared scene."""
            try:
                for monitor in getattr(self, 'search_monitors', []):
                    if monitor is not self._contact_monitor:
                        monitor.close()
            finally:
                super().close()

    environment = SearchPhysicsEnvironment(cfg)
    try:
        for monitor in environment.search_monitors:
            monitor.start()
            if not monitor.available:
                raise RuntimeError(monitor.reason)
    except BaseException:
        environment.close()
        raise
    return environment


def run_batch(args_list, configs):
    """Assemble native resources, then delegate device-side flight execution to the BC core."""
    import torch
    from autonomous.behavior_cloning.batch_flight import run_batch_flights
    from autonomous.behavior_cloning.batch_hooks import BatchLearningHooks
    from autonomous.environment.definitions import TargetRelativeState
    from autonomous.evaluation.recorder import FlightRunRecorder
    from interface.flight_control import FlightControl
    from interface.isaac.isaac_learning import FlightLearningHooks
    from interface.isaac.isaac_physx_bridge import build_environment_config

    torch.set_num_threads(1)
    physics_args = argparse.Namespace(**vars(args_list[0]))
    physics_args.experiment_plan = None
    cfg = build_environment_config(physics_args, configs[0])
    cfg.scene.num_envs = len(args_list)
    cfg.scene.clone_in_fabric = False
    # Batches never run the live eight-family planner; viewpoint cases fly the scene's exported goals instead.
    cfg.enable_region_commands = cfg.enable_region_inspection = False
    viewpoint_table = batch_viewpoint_table(configs[0], [args.experiment_plan for args in args_list])
    environment = _create_environment(cfg, args_list, viewpoint_table)
    writers, hooks, controls = [], [], []
    try:
        task = environment.task
        initial = []
        for index, args in enumerate(args_list):
            # CPU sampling preserves the ordinary runner's seed contract, independent of GPU batch ordering.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(args.seed)
                initial.append(task.reset(torch.tensor([index], device=task.device), seed=args.seed,
                                          sampling_device="cpu"))
            args.scene_metadata = environment.get_scene_metadata()
            args.scene_metadata['collision_monitor'] = environment.search_monitors[index].metadata()
            for key in ('inspector_prim', 'inspection_camera_prim', 'overview_camera_prim'):
                args.scene_metadata[key] = args.scene_metadata[key].replace('/env_0/', f'/env_{index}/')
            args.runtime_metadata.update(simulation_device=str(environment.device), policy_device=str(task.device),
                search_execution='gpu_tensor_batch_v2', batch_environments=len(args_list), lane=index,
                view_planner='fibonacci_sphere_nbv', attitude_controller='target_center_minimum_roll')
            if viewpoint_table is not None:
                args.runtime_metadata.update(view_planner='fibonacci_sphere_nbv+exported_viewpoint_goals',
                    viewpoint_table={'scene_mode': viewpoint_table['scene_mode'],
                                     'sha256': viewpoint_table['table_sha256']})
            hook = FlightLearningHooks(args, environment.search_missions[index])
            hooks.append(hook)
            writer = FlightRunRecorder(args, environment.search_missions[index])
            writers.append(writer)
            hook.start_recording(SimpleNamespace(policy_cfg=environment.search_policies[index]), writer,
                                 configs[index], mission=environment.search_missions[index])
            hook.begin_episode(1, args.seed)
            writer.begin_episode()
            controls.append(FlightControl(args.out_dir))
        task.set_abort_trigger_step(-1)
        state = TargetRelativeState(*[torch.cat([getattr(item, field) for item in initial]) for field in
            ('position_m', 'quaternion_xyzw', 'linear_velocity_mps', 'angular_velocity_radps')])
        body = environment._inspector
        body.reset()
        position = state.position_m + environment.scene.env_origins + environment._mission_origin_offset
        body.write_root_pose_to_sim_index(root_pose=torch.cat((position, state.quaternion_xyzw), dim=1))
        body.write_root_link_velocity_to_sim_index(root_velocity=torch.cat(
            (state.linear_velocity_mps, state.angular_velocity_radps), dim=1))
        environment.scene.write_data_to_sim()
        for monitor in environment.search_monitors:
            monitor.reset()
        controller = None
        if args_list[0].controller == 'bc':
            from autonomous.controllers.bc_controller import BCFlightController
            from autonomous.behavior_cloning.bc_model import mission_contract
            if any(mission_contract(mission) != mission_contract(environment.search_missions[0])
                   for mission in environment.search_missions[1:]):
                raise ValueError('One BC inference batch requires a matching checkpoint contract for every case')
            controller = BCFlightController(environment.search_missions[0], args_list[0].checkpoint,
                                            device=task.device, validate_on_device=True)
            for args in args_list:
                args.runtime_metadata.update(controller.metadata)
        learning = BatchLearningHooks(hooks, environment.search_missions, environment.search_policies, task.device)

        def physics_step(forces, torques):
            """Apply the whole device batch; CPU callbacks report contacts but do not compute flight state."""
            body.permanent_wrench_composer.set_forces_and_torques_index(
                forces=forces[:, None, :], torques=torques[:, None, :],
                body_ids=environment._body_ids, is_global=True)
            for _ in range(cfg.decimation):
                environment.hold_retired_flight_rows()
                environment.scene.write_data_to_sim()
                environment.sim.step(render=False)
                environment.scene.update(cfg.sim.dt)
                environment.hold_retired_flight_rows()
            contacts = [monitor.snapshot() for monitor in environment.search_monitors]
            if not all(available for _, available in contacts):
                raise RuntimeError('Native contact monitoring failed in a BC batch')
            return environment._read_inspector_state(), torch.tensor(
                [detected for detected, _ in contacts], dtype=torch.bool, device=task.device)

        run_batch_flights(task, state, environment.search_missions, environment.search_policies,
            [args.experiment_plan for args in args_list], args_list[0].assessment_limits,
            writers, hooks, controls, physics_step, controller=controller, learning=learning,
            retire_rows=environment.retire_flight_rows, viewpoint_table=viewpoint_table)
    except BaseException as exc:
        for writer in writers:
            if not writer.closed:
                writer.note_runtime_failure(str(exc))
                writer.end_episode(partial=True, reason='runtime_failure')
                writer.finish(state='failed', error=str(exc))
        raise
    finally:
        # Every native owner gets its cleanup even if a disk write or another close callback fails.
        with ExitStack() as cleanup:
            cleanup.callback(environment.close)
            for control in controls:
                cleanup.callback(control.close)
            for hook, writer in zip(hooks, writers):
                cleanup.callback(hook.close, 'completed' if writer.state == 'completed' else 'failed')


def batch_viewpoint_table(config, plans):
    """The scene's checked viewpoint table when some case names one (viewpoint-family cases), else None.

    Every such case must name the repository table of the batch's scene; the scene geometry is verified later,
    once the native scene has loaded.
    """
    from autonomous.behavior_cloning.flight_cases import viewpoint_table_sha256

    named = {viewpoint_table_sha256(case['viewpoint_table']) for plan in plans
             for case in plan['scenarios'] if 'viewpoint_table' in case}
    if not named:
        return None
    from interface.group1.viewpoint_table import read_viewpoint_table

    table = read_viewpoint_table(config.get('group1_scene_mode') if config.get('scene') == 'group1' else 'simple')
    if named != {table['table_sha256']}:
        raise ValueError('Viewpoint cases were planned with another viewpoint table than the scene now has; '
                         'plan them again (optimize a new teacher) after regenerating the table')
    return table


def main(argv=None):
    """Start one headless Isaac application for compatible BC cases, validating capabilities before startup."""
    from autonomous.evaluation.artifact_io import atomic_json, read_json
    from autonomous.behavior_cloning.flight_cases import EXPERIMENT_SCHEMA
    from launchers.run_autonomous import build_parser
    from interface.isaac.isaac_simulation_adapter import prepare_run_arguments
    from interface.isaac.runtime_bootstrap import prepare_isaac_runtime
    from interface.isaac.bc_search_runner import validate_batch_capabilities
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    request = read_json(parser.parse_args(argv).request)
    if request.get('schema') != 'jwst-bc-search-batch-v2' or not 1 <= len(request['cases']) <= 256:
        raise ValueError('Invalid BC GPU batch request')
    native_parser = build_parser()
    AppLauncher.add_app_launcher_args(native_parser)
    args_list, configs = [], []
    shared_config = None
    for case in request['cases']:
        directory = Path(case['directory'])
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / 'metrics').exists():
            raise ValueError('Native GPU cases require an unused attempt directory')
        config = {**case['config'], 'seed': case['scenario']['seed']}
        identity = {key: value for key, value in config.items() if key not in {'seed', 'episode_length_steps'}}
        if shared_config is not None and identity != shared_config:
            raise ValueError('A GPU BC batch must use one shared scene and runtime configuration')
        shared_config = identity
        arguments = list(case.get('runtime_args', ()))
        validate_batch_capabilities(config, arguments)
        if '--bc-dataset-dir' in arguments:
            arguments[arguments.index('--bc-dataset-dir') + 1] = str(directory / 'dataset')
        atomic_json(directory / 'run_config.json', config)
        atomic_json(directory / 'experiment.json', {'schema': EXPERIMENT_SCHEMA,
                    'parameters': case['parameters'], 'scenarios': [case['scenario']]})
        atomic_json(directory / 'limits.json', request['limits'])
        args = native_parser.parse_args([*arguments, '--run-config', str(directory / 'run_config.json'),
            '--flight-experiment', str(directory / 'experiment.json'),
            '--acceptance-limits', str(directory / 'limits.json'),
            '--out-dir', str(directory / 'metrics'), '--run-id', directory.name, '--device', 'cuda:0',
            '--livestream', '0', '--viz', 'none', '--no-u2-handoff'])
        configs.append(prepare_run_arguments(args))
        args.backend = 'isaac_physx'
        prepare_isaac_runtime(args)
        args_list.append(args)
    application = AppLauncher(args_list[0]).app
    import os
    import signal

    def request_stop(signum, frame):
        """Only set a flag in the signal handler; tensor flush and writer cleanup occur in the loop."""
        os.environ['JWST_BC_STOP_REQUESTED'] = '1'

    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, request_stop)
    code = 1
    try:
        run_batch(args_list, configs)
        code = 0
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        application.close(exit_code=code)


if __name__ == '__main__':
    main()
