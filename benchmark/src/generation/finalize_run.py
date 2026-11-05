"""Finish a sharded run on the host: verify every frame checkpoint, refine the boxes the
shards deferred, run both validators, and write launch_result.json.

Stage classification for the cpu partition: the refined-bbox pass is scipy.ndimage
connected components over segmentation PNGs, the validators read PNG and JSON files;
neither has a device code path in this pipeline, so this is host work by construction.

Usage: finalize_run.py <bundle>/<config.yaml> <run_dir> [--workers N]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import yaml


def refine_frame(args):
    """Refine one frame's boxes from its segmentation; returns (frame, error or None)."""
    dataset, frame, min_component_pixels = args
    from factory.bbox_refinement import generate_refined_bbox_preview, refine_semantic_bboxes, save_refined_bboxes
    dataset = Path(dataset)
    try:
        result = refine_semantic_bboxes(
            segmentation_image=dataset / f'semantic_segmentation_{frame:04d}.png',
            segmentation_classes_json=dataset / f'segmentation_classes_{frame:04d}.json',
            min_component_pixels=min_component_pixels)
        save_refined_bboxes(result, dataset / f'refined_bbox_{frame:04d}.json')
        generate_refined_bbox_preview(dataset / f'rgb_rt_{frame:04d}.png', result, dataset / f'refined_bbox_preview_{frame:04d}.png')
        return frame, None
    except Exception as error:  # reported per frame, then the run fails loudly below
        return frame, f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('config')
    parser.add_argument('run_dir')
    parser.add_argument('--workers', type=int, default=max(1, os.cpu_count() // 2))
    args = parser.parse_args()
    started = time.time()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    factory = Path(cfg['project']['root']).resolve()
    sys.path.insert(0, str(factory))
    from factory.checkpoints import complete_frame, verify_resume
    from factory.shards import frames_missing_refinement
    from split_registry import check_binding, export_run
    check_binding(cfg)
    run = Path(args.run_dir).resolve()
    from factory.config import ExperimentConfig
    from factory.experiment import ExperimentManager
    manager = ExperimentManager(ExperimentConfig(config_path))
    identity = manager.build_identity()
    verify_resume(run, identity, manager.config_checksum, manager.scene_checksum, cfg)
    dataset = run / 'dataset'
    frames = int(cfg['dataset']['frames'])
    print(f'Finalize: run={run} frames={frames} workers={args.workers} job={os.environ.get("SLURM_JOB_ID", "none")}', flush=True)
    print('Stage: refined-bbox connected components and validators; host-only code path (scipy.ndimage, PIL), no device work', flush=True)

    print(f'Verifying {frames} frame checkpoints against the bytes on disk...', flush=True)
    incomplete = [frame for frame in range(frames) if not complete_frame(dataset, frame)]
    if incomplete:
        print(f'{len(incomplete)} frame(s) have no verified checkpoint, first: {incomplete[:10]}', flush=True)
        raise SystemExit(f'Run is not complete; render the missing frames first ({len(incomplete)} missing)')
    print('Every frame has a verified checkpoint', flush=True)

    refinement = cfg.get('bbox_refinement', {})
    refined = 0
    if refinement.get('enabled', False):
        todo = frames_missing_refinement(dataset, frames)
        print(f'Refined bboxes missing on {len(todo)} of {frames} frames; refining with {args.workers} processes', flush=True)
        min_pixels = int(refinement.get('min_component_pixels', 50))
        failures = []
        with Pool(args.workers) as pool:
            for done, (frame, error) in enumerate(pool.imap_unordered(refine_frame, [(str(dataset), f, min_pixels) for f in todo]), 1):
                if error:
                    failures.append((frame, error))
                    print(f'  frame {frame:04d} FAILED: {error}', flush=True)
                elif done % 100 == 0 or done == len(todo):
                    print(f'  refined {done}/{len(todo)} ({time.time() - started:.0f}s)', flush=True)
        refined = len(todo) - len(failures)
        if failures:
            raise SystemExit(f'{len(failures)} frame(s) failed bbox refinement')
        still_missing = frames_missing_refinement(dataset, frames)
        if still_missing:
            raise SystemExit(f'Refined artifacts still missing after the pass: {still_missing[:10]}')
        print(f'Refined bboxes present on {frames}/{frames} frames', flush=True)

    contract = cfg['dataset_contract']['semantic_contract']
    resolution = cfg['camera']['resolution']
    validation_command = [sys.executable, str(factory.parent / 'validation/validate_group1_sample.py'),
        str(dataset), '--contract', contract, '--frames', str(frames),
        '--width', str(resolution['width']), '--height', str(resolution['height'])]
    if cfg.get('experiment_controller') or cfg.get('experiment_name', '').startswith('g2_04_2_'):
        validation_command += ['--min-height', '1080']
    print('Running the nominal validator...', flush=True)
    validation = subprocess.run(validation_command)
    print('Running the schema v2 validator...', flush=True)
    schema_check = subprocess.run([sys.executable, str(factory.parent / 'validation/validate_schema_v2.py'),
        str(dataset), '--config', str(config_path)])
    shard_results = sorted(str(p.name) for p in run.glob('shard_result_*.json'))
    result = {'job_id': os.environ.get('SLURM_JOB_ID'), 'renderer_exit': 0,
        'validator_exit': validation.returncode, 'schema_validator_exit': schema_check.returncode,
        'elapsed_seconds': time.time() - started, 'container_image': None,
        'input_config': str(config_path), 'source_bundle': str(config_path.parent),
        'status': 'pass' if validation.returncode == 0 and schema_check.returncode == 0 else 'fail',
        'scope': 'Nominal artifacts and synthetic schema v2; GPU replay and full sensor contract acceptance pending',
        'finalize': {'workers': args.workers, 'refined_frames': refined, 'shard_results': shard_results}}
    (run / 'launch_result.json').write_text(json.dumps(result, indent=2))
    print(f'{result["status"]}: {run / "launch_result.json"} ({result["elapsed_seconds"]:.0f}s)', flush=True)
    if cfg.get('split_binding') and schema_check.returncode == 0:
        try:
            receipt = export_run(cfg, run)
        except Exception as error:
            result['status'] = 'fail'
            result['split_lineage_error'] = str(error)
            (run / 'launch_result.json').write_text(json.dumps(result, indent=2))
            raise
        print(f'Split lineage exported: {receipt}', flush=True)
    if result['status'] != 'pass':
        raise SystemExit(f'Incomplete or invalid run: {run}')


if __name__ == '__main__':
    main()
