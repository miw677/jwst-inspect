"""Exercise Factory frozen packets and native RT/PT capture at recorded flight poses."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'benchmark/src/generation'))
sys.path.insert(0, str(ROOT/'benchmark/.native-runtime/triplet-consumer'))


def native(args):
    import faulthandler
    faulthandler.dump_traceback_later(float(os.environ.get('TRIPLET_STACK_DUMP_S','180')),repeat=False)
    from isaacsim import SimulationApp
    inputs = json.loads((args.run/'inputs.json').read_text())
    width, height = inputs[0]['frame']['resolution']
    app = SimulationApp(dict(headless=True, width=width, height=height, multi_gpu=False,
                             limit_cpu_threads=int(os.environ['SLURM_CPUS_PER_TASK'])),
                        experience='/isaac-sim/apps/isaacsim.exp.base.python.kit')
    exit_code=0
    try:
        import carb
        import omni.usd
        import omni.timeline
        import omni.kit.viewport.utility as vp
        from omni.kit.widget.viewport import ViewportWidget
        from pxr import Gf, Usd, UsdGeom
        from factory.replicator import ReplicatorManager
        from factory.frozen_raster import install, digest
        from capture_helpers import build_viewport_factory_class, drive_updates, wait_for_viewport_frames_steps
        import numpy as np
        timeline=omni.timeline.get_timeline_interface()
        timeline.stop();timeline.set_auto_update(False)
        context=omni.usd.get_context()
        print(f'Opening native stage={args.scene}',flush=True)
        context.open_stage(str(args.scene))
        print('Native stage opened; warming renderer',flush=True)
        for _ in range(int(os.environ.get('TRIPLET_OPEN_UPDATES','20'))): app.update()
        stage=context.get_stage()
        if args.probe_settings:
            sys.path.insert(0,str(ROOT/'benchmark/src/dashboard'))
            from probe_lighting import apply
            apply(stage,args.probe_settings)
            print('Applied probe lighting to isolated stage',flush=True)
        camera_path='/World/ReadinessCamera'
        camera=UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
        assert camera
        camera.CreateHorizontalApertureOffsetAttr(0);camera.CreateVerticalApertureOffsetAttr(0)
        overview=vp.get_active_viewport()
        if overview: overview.updates_enabled=False
        widget=ViewportWidget(usd_context_name='',camera_path=camera_path,resolution=(width,height),visible=False)
        viewport=widget.viewport_api;viewport.lock_to_render_result=True
        viewport.updates_enabled=True;viewport.freeze_frame=False
        print(f'Viewport ready product={viewport.render_product_path}',flush=True)
        def validate(viewport):
            expected=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim()))
            actual=np.array(viewport.transform)
            if not np.allclose(expected,actual,atol=float(os.environ.get('TRIPLET_CAMERA_ATOL','0.0001')),rtol=0):
                raise ValueError(f'Rendered camera mismatch: expected={expected.tolist()} actual={actual.tolist()}')
        factory_type=build_viewport_factory_class(ReplicatorManager,viewport=viewport,capture_to_file=vp.capture_viewport_to_file,validate_view=validate)
        factory=factory_type(dict(project=dict(root=str(args.run)),output=dict(directory='.'),camera=dict(resolution=dict(width=width,height=height)),dataset=dict(sensors={}),renderer=dict(mode='counterfactual',pathtraced=dict(samples_per_pixel=args.spp),raster=dict(enabled=True,packet_root=str(args.run/'packets'),capture_mode='held' if args.held else 'deferred'))))
        factory.initialize(camera_path)
        observed=[]
        original_capture=factory._capture_renderer_steps
        def observed_capture(camera_path,renderer_mode,output_name,path_trace_spp=None):
            yield from original_capture(camera_path,renderer_mode,output_name,path_trace_spp)
            mode=factory.settings.get('/rtx/rendermode')
            if mode!=renderer_mode:raise ValueError(f'Renderer mode drift: {mode} != {renderer_mode}')
            validate(viewport)
            observed.append(dict(output=output_name,mode=mode,captured_ns=time.monotonic_ns(),product=factory.render_product_path,
                                 camera_world_transform=[list(r) for r in viewport.transform],
                                 settings={key:factory.settings.get(key) for key in (
                                     '/rtx/pathtracing/spp','/rtx/pathtracing/totalSpp','/rtx/pathtracing/maxBounces',
                                     '/rtx/post/tonemap/op','/rtx/post/tonemap/exposureTime',
                                     '/rtx/post/tonemap/filmIso','/rtx/post/tonemap/fNumber')}))
        factory._capture_renderer_steps=observed_capture
        completed=[]
        for index in range(args.start,args.stop):
            row=inputs[index];frame=row['frame'];directory=args.run/'rtx'/f'{index:04d}'
            receipt=directory/'receipt.json'
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                for name,value in saved['rgb_sha256'].items():
                    assert digest(directory/name)==value
                print(f'Native cached frame={index}',flush=True);continue
            directory.mkdir(parents=True,exist_ok=True)
            print(f'Preparing native frame={index}',flush=True)
            camera.MakeMatrixXform().Set(Gf.Matrix4d(*[v for r in frame['camera_world_transform_gt'] for v in r]))
            calibration=frame['camera_calibration']
            for attr,key in ((camera.GetFocalLengthAttr(),'focal_length'),(camera.GetHorizontalApertureAttr(),'horizontal_aperture'),(camera.GetVerticalApertureAttr(),'vertical_aperture')):attr.Set(calibration[key])
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(*calibration['clipping_range']))
            body=UsdGeom.Xformable(stage.GetPrimAtPath(frame['scene']['inspector_prim']))
            pose=frame['body_world_pose_xyzw_gt'];matrix=Gf.Matrix4d(1)
            matrix.SetRotate(Gf.Quatd(pose[6],Gf.Vec3d(*pose[3:6])));matrix.SetTranslateOnly(Gf.Vec3d(*pose[:3]));body.MakeMatrixXform().Set(matrix)
            viewport.camera_path=camera_path
            viewport.set_texture_resolution((width,height));factory._last_viewport_resolution=(width,height)
            factory.settings.set('/rtx/rendermode',factory.realtime_renderer)
            print(f'Waiting for rendered view frame={index} updates={viewport.updates_enabled} frozen={viewport.freeze_frame}',flush=True)
            drive_updates(wait_for_viewport_frames_steps(viewport),app.update)
            print(f'Rendered view ready frame={index}',flush=True)
            validate(viewport)
            identity=dict(run_id=args.run.name,episode_id=0,seed=frame['seed'],control_step=frame['control_step'])
            def state():
                return dict(scope='paused authored USD replay; no active PhysX trajectory',timeline_time=timeline.get_current_time(),timeline_playing=timeline.is_playing(),camera=[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())],body=[list(r) for r in UsdGeom.XformCache().GetLocalToWorldTransform(body.GetPrim())])
            before=state();assert not before['timeline_playing']
            faulthandler.dump_traceback_later(float(os.environ.get('TRIPLET_STACK_DUMP_S','180')),repeat=False)
            began=time.monotonic()
            packet=factory.begin_frozen_raster(index,camera_path,time_code=0,freeze_state=before,capture_identity=identity)
            factory.output_dir=str(directory)
            observed.clear()
            drive_updates(factory.capture_pair_steps(index,camera_path),app.update)
            rt=directory/f'rgb_rt_{index:04d}.png';pt=directory/f'rgb_pt_{index:04d}.png'
            if args.held:
                packet.request_held_render(realtime_rgb=rt,pathtraced_rgb=pt)
                wait_started=time.monotonic();last_heartbeat=wait_started
                try:
                    while not (packet.directory/'raster/result.json').exists():
                        failure=packet.directory/'held_worker_error.json'
                        if failure.exists():raise RuntimeError(failure.read_text())
                        if state()!=before:raise ValueError('Owner state changed while Raster was inside freeze')
                        if time.monotonic()-wait_started>float(os.environ.get('TRIPLET_HELD_STALL_S','900')):
                            raise TimeoutError('Raster worker stalled inside freeze')
                        # Do not advance Kit or rebind its viewport while the external renderer finishes.
                        time.sleep(float(os.environ.get('TRIPLET_HELD_POLL_S','0.02')))
                        if time.monotonic()-last_heartbeat>float(os.environ.get('TRIPLET_HELD_HEARTBEAT_S','10')):
                            print(f'Freeze held for Raster frame={index} elapsed_s={time.monotonic()-wait_started:.1f}',flush=True)
                            last_heartbeat=time.monotonic()
                finally:
                    pass
                print(f'Raster observed complete before freeze release frame={index}',flush=True)
            try:packet.finish(stage=stage,freeze_state=state())
            except Exception:
                from factory.frozen_raster import sampled_layer
                sampled_layer(stage,0).Export(str(directory/'failed_post_capture.usda'))
                raise
            record=dict(identity,frame_id=index,freeze_check='passed',freeze_scope=before['scope'],resolution=[width,height],camera_world_transform_gt=before['camera'],source_frame_sha256=row['sha256'])
            rt=directory/f'rgb_rt_{index:04d}.png';pt=directory/f'rgb_pt_{index:04d}.png'
            packet.seal(frame_record=record,realtime_rgb=rt,pathtraced_rgb=pt)
            install(receipt,dict(frame=record,elapsed_s=time.monotonic()-began,observed=observed,capture_mode='held' if args.held else 'deferred',render_s=factory.last_render_s,rgb_sha256={p.name:digest(p) for p in (rt,pt)}))
            faulthandler.cancel_dump_traceback_later()
            completed.append(index)
            print(f'Native complete frame={index} range={args.start}:{args.stop} elapsed_s={time.monotonic()-began:.3f}',flush=True)
        widget.destroy()
        install(args.run/f'native_{args.start}_{args.stop}.json',dict(completed=completed,job_id=os.environ['SLURM_JOB_ID'],scope='Same paused authored USD state and rendered camera per new RT/PT pair and Raster packet'))
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code=1
        raise
    finally:app.close(exit_code=exit_code)


def raster(args):
    from factory.frozen_raster import render_packet
    for index in range(args.start,args.stop):
        packet=args.run/'packets'/f'raster_packet_{index:04d}'
        if (packet/'raster/result.json').exists():
            print(f'Raster cached frame={index}',flush=True);continue
        render_packet(packet,arm=args.arm,python=args.raster_python)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['native','raster'])
    parser.add_argument('--held',action='store_true',help='Hold each native capture state until its Raster worker has completed')
    for name in ('run','scene','arm','raster-python'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--start',type=int,default=int(os.environ.get('TRIPLET_START','0')))
    parser.add_argument('--stop',type=int,default=int(os.environ.get('TRIPLET_STOP','3')))
    parser.add_argument('--probe-settings',type=Path)
    parser.add_argument('--spp',type=int,default=int(os.environ.get('TRIPLET_PT_SPP','128')))
    args=parser.parse_args()
    if args.phase=='native':native(args)
    else:raster(args)
