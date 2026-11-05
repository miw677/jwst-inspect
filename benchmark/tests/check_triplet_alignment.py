"""Check that each Raster frame lands on the pixels of its RT/PT pair: lit RTX pixels must fall on Raster geometry."""
import argparse
import json
import os
from pathlib import Path

import cupy as cp
import numpy as np
from PIL import Image


def grow(mask, steps):
    """Dilate a mask by whole pixels, so antialiased silhouette edges count as on the geometry."""
    for _ in range(steps):
        mask = mask | cp.roll(mask, 1, 0) | cp.roll(mask, -1, 0) | cp.roll(mask, 1, 1) | cp.roll(mask, -1, 1)
    return mask


def lit_mask(path, level, min_neighbours):
    """RTX pixels bright enough to be geometry, without isolated stars."""
    rgb = cp.asarray(np.asarray(Image.open(path).convert('RGB')), dtype=cp.float32)
    lit = (0.2126*rgb[..., 0] + 0.7152*rgb[..., 1] + 0.0722*rgb[..., 2]) > level
    neighbours = sum(cp.roll(cp.roll(lit, dy, 0), dx, 1).astype(cp.int8) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    return lit & (neighbours >= min_neighbours)


def run(packets, rtx, out):
    level = float(os.environ.get('TRIPLET_ALIGN_LIT_LEVEL', '40'))
    min_neighbours = int(os.environ.get('TRIPLET_ALIGN_MIN_NEIGHBOURS', '3'))
    edge_px = int(os.environ.get('TRIPLET_ALIGN_EDGE_PX', '2'))
    shift_px = int(os.environ.get('TRIPLET_ALIGN_CONTROL_SHIFT_PX', '25'))
    stretch = float(os.environ.get('TRIPLET_ALIGN_CONTROL_STRETCH', '1.1435'))
    device = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print(f'Triplet alignment start packets={packets} rtx={rtx} device={device} lit_level={level} edge_px={edge_px} shift_px={shift_px} stretch={stretch}', flush=True)
    rows = []
    for packet in sorted(packets.glob('raster_packet_*')):
        index = int(packet.name.rsplit('_', 1)[1])
        depth = cp.asarray(np.load(packet/'raster'/f'frame_{index:04d}__distance_to_camera.npy')).squeeze()
        geometry = grow(cp.isfinite(depth) & (depth > 0), edge_px)
        height = geometry.shape[0]
        rows_from = cp.clip(((cp.arange(height) - height/2)/stretch + height/2).astype(cp.int64), 0, height - 1)
        # controls the check must fail: the same geometry shifted sideways and stretched vertically
        masks = {'aligned': geometry, 'shifted_control': cp.roll(geometry, shift_px, 1), 'stretched_control': geometry[rows_from]}
        row = dict(frame_id=index, raster_geometry_share=float(geometry.mean()))
        for name in ('rt', 'pt'):
            lit = lit_mask(rtx/f'{index:04d}'/f'rgb_{name}_{index:04d}.png', level, min_neighbours)
            count = int(lit.sum())
            row[f'{name}_lit_px'] = count
            for label, mask in masks.items():
                row[f'{name}_lit_on_{label}'] = int((lit & mask).sum())/count if count else None
        rows.append(row)
        print(f'Triplet alignment frame={index} rt_on={row["rt_lit_on_aligned"]:.4f} pt_on={row["pt_lit_on_aligned"]:.4f} pt_shifted={row["pt_lit_on_shifted_control"]:.4f} pt_stretched={row["pt_lit_on_stretched_control"]:.4f}', flush=True)
    if not rows:
        raise ValueError(f'No Raster packets with raw buffers under {packets}')
    record = dict(packets=str(packets), rtx=str(rtx), device=device, job_id=os.environ.get('SLURM_JOB_ID'), lit_level=level,
                  min_neighbours=min_neighbours, edge_px=edge_px, control_shift_px=shift_px, control_stretch=stretch,
                  scope='geometric pair matching of Raster against RT/PT; no appearance or lighting comparison', rows=rows)
    temporary = out.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=1))
    temporary.replace(out)
    print(f'Triplet alignment done frames={len(rows)} out={out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packets', type=Path, required=True, help='folder of raster_packet_<frame> packets with raw Raster buffers')
    parser.add_argument('--rtx', type=Path, required=True, help='folder of <frame>/rgb_rt_<frame>.png and rgb_pt_<frame>.png')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.packets, args.rtx, args.out)
