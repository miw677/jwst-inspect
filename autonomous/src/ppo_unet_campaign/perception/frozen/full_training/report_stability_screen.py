"""Verify sealed archives, extract metadata only, and plot unsmoothed epoch logs."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import statistics
import tarfile
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

parser = argparse.ArgumentParser()
parser.add_argument('--receipts', type=Path, required=True)
parser.add_argument('--archives', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
HERE = args.output.resolve()
HERE.mkdir(parents=True, exist_ok=False)
receipt_path = args.receipts.resolve()
receipts = json.loads(receipt_path.read_text())
sha = lambda data: hashlib.sha256(data).hexdigest()

# Fail before opening any archive if the download differs from the sealed receipt.
for receipt in receipts:
    archive = args.archives.resolve() / PurePosixPath(receipt['archive']).name
    assert archive.stat().st_size == receipt['bytes'], archive.name
    assert sha(archive.read_bytes()) == receipt['sha256'], archive.name

sources, runs = [], {}
for receipt in receipts:
    archive = args.archives.resolve() / PurePosixPath(receipt['archive']).name
    run = receipt['run']
    output = HERE / 'metadata' / run
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        manifest_bytes = tar.extractfile(f'{run}/MANIFEST.json').read()
        assert sha(manifest_bytes) == receipt['manifest_sha256'], run
        manifest = json.loads(manifest_bytes)
        assert manifest['test_evaluated'] is False
        metadata_hashes = {}
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix not in ('.json', '.jsonl', '.log', '.out', '.txt'):
                continue
            assert len(path.parts) == 2 and path.parts[0] == run and '..' not in path.parts
            assert member.size < 20_000_000
            data = tar.extractfile(member).read()
            if path.name != 'MANIFEST.json':
                expected = manifest['files'][path.name]
                assert len(data) == expected['bytes'] and sha(data) == expected['sha256'], member.name
            (output / path.name).write_bytes(data)
            metadata_hashes[path.name] = sha(data)
    epochs = [json.loads(line) for line in (output / 'epoch_metrics.jsonl').read_text().splitlines() if line]
    tp = json.loads((output / 'throughput.json').read_text())
    rm = json.loads((output / 'run_manifest.json').read_text())
    assert [row['epoch'] for row in epochs] == list(range(1, 31))
    assert tp['test_evaluated'] is False and rm['test_payloads_accessed'] is False
    assert tp['seed'] == 1 and tp['train_frames'] == 256 and tp['img'] == '512x288'
    assert tp['batch'] == 1 and tp['aug'] == 'none' and tp['lr_schedule'] == 'cosine'
    assert tp['warmup_epochs'] == 1 and tp['class_weights'] == 'median_freq'
    assert len(rm['train_ids']) == 256 and len(rm['val_ids']) == 64
    for row in epochs:
        for view in row['validation'].values():
            assert view['core_classes'] == ['sunshield', 'mirror', 'bus']
            assert not view['core_classes_missing'] and view['frames'] == 64
            assert sum(map(sum, view['confusion'])) == 64 * 1920 * 1080
    runs[run] = dict(epochs=epochs, throughput=tp, manifest=rm)
    sources.append(dict(run=run, job_id=receipt['job_id'], archive=archive.name,
                        archive_bytes=receipt['bytes'], archive_sha256=receipt['sha256'],
                        manifest_sha256=receipt['manifest_sha256'], metadata_sha256=metadata_hashes,
                        archive_verified=True, metadata_verified=True,
                        custodian_sealed=manifest['custodian_sealed']))

base = runs['screen-bn-ema-seed1-001']['manifest']
for run in runs.values():
    assert run['manifest']['train_ids'] == base['train_ids']
    assert run['manifest']['val_ids'] == base['val_ids']

series_spec = [
    ('BN raw', 'screen-bn-ema-seed1-001', 'raw', '#4273aa', 'o'),
    ('BN EMA 0.99', 'screen-bn-ema-seed1-001', 'ema', '#1c997c', 's'),
    ('BN ACCUM4 raw', 'screen-bn-accum4-seed1-001', 'raw', '#c98329', '^'),
    ('GN8 raw', 'screen-gn-seed1-001', 'raw', '#9756ae', 'D'),
]
series = {}
def describe(values):
    n = len(values)
    x = list(range(11, 31))
    xm, ym = statistics.mean(x), statistics.mean(values)
    slope = sum((a-xm)*(b-ym) for a,b in zip(x, values)) / sum((a-xm)**2 for a in x)
    residuals = [b-(ym+slope*(a-xm)) for a,b in zip(x, values)]
    return dict(minimum=min(values), maximum=max(values), range=max(values)-min(values),
                mean=ym, population_stdev=statistics.pstdev(values),
                linear_trend_per_epoch=slope, detrended_population_stdev=statistics.pstdev(residuals),
                epoch11=values[0], epoch30=values[-1],
                decreasing_transitions=sum(b<a for a,b in zip(values, values[1:])))

for label, run, view, color, marker in series_spec:
    epochs = runs[run]['epochs']
    values = [row['validation'][view]['mIoU_core'] for row in epochs]
    bus = [row['validation'][view]['per_class']['bus']['IoU'] for row in epochs]
    stats = describe(values[10:])
    stats.update(bus_mean=statistics.mean(bus[10:]), bus_minimum=min(bus[10:]))
    series[label] = dict(run=run, view=view, core_mIoU=values, bus_IoU=bus,
                         train_loss=[row['train_loss'] for row in epochs], statistics_epochs11to30=stats,
                         optimizer_steps_total=runs[run]['throughput']['optimizer_steps_total'],
                         runtime_seconds=runs[run]['throughput']['end_to_end_wall_seconds'],
                         peak_reserved_vram_gb=runs[run]['throughput']['peak_vram_reserved_gb'])

summary = dict(schema='unet-exploratory-screen-report-v1',
               implementation_commit='1405a0ccc1bcc7cc5df602dcf0113e4122b544b8',
               prerequisite_commit='ef756010d2ef9de8eda5308c72dae6ace8fd937d',
               receipt_sha256=sha(receipt_path.read_bytes()), sources=sources,
               contract=dict(seed=1, epochs=30, train_frames=256, val_frames=64,
                             input_width=512, input_height=288, native_validation_width=1920,
                             native_validation_height=1080, core_classes=['sunshield', 'mirror', 'bus'],
                             stats_window=[11,30], test_evaluated=False, full_recipe_confirmed=False,
                             identical_frame_ids_verified=True, unsmoothed=True,
                             bn_raw_ema_share_training_path=True), series=series,
               interpretation='Temporal dispersion includes learning trend and oscillation; epochs are not independent seeds.')
(HERE / 'screen_report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'legend.fontsize': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), layout='constrained')
fig.suptitle('UNet stability screening — actual epoch measurements\n'
             'Exploratory • input 512×288 • validation 1920×1080 • core: sunshield / mirror / bus',
             fontsize=15, weight='bold')
fig.supxlabel('Epoch • fixed 256 train / 64 validation frames • seed 1 • no test evaluation', fontsize=11)
epochs = list(range(1,31))
for label, run, view, color, marker in series_spec:
    data = series[label]
    kw = dict(label=label, color=color, marker=marker, markersize=3.4, linewidth=1.6, alpha=0.95)
    axes[0,0].plot(epochs, data['core_mIoU'], **kw)
    axes[0,1].plot(epochs, data['bus_IoU'], **kw)
    axes[1,0].plot(epochs[10:], data['core_mIoU'][10:], **kw)
    if view == 'raw':
        axes[1,1].plot(epochs, data['train_loss'], **kw)

axes[0,0].set(title='Core mIoU • all 30 epochs', ylabel='Native validation core mIoU', ylim=(0,0.8))
axes[0,1].set(title='Bus IoU • all 30 epochs', ylabel='Native validation bus IoU', ylim=(0,0.6))
axes[1,0].set(title='Core mIoU • prespecified window 11–30', ylabel='Native validation core mIoU', ylim=(0.4,0.75))
axes[1,1].set(title='Training loss • three training paths', ylabel='Mean weighted cross-entropy')
axes[1,1].set_ylim(bottom=0)
axes[0,0].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95)
axes[1,1].text(0.97,0.92, 'BN raw + EMA share one loss curve', transform=axes[1,1].transAxes,
               ha='right', va='top', fontsize=10, color='#444444')
for ax in axes.flat:
    ax.grid(True, color='#e0e4e9', alpha=0.8, linewidth=0.7)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlim(1,30)
for ax in (axes[0,0], axes[0,1], axes[1,1]):
    ax.axvspan(10.5,30, color='#64748b', alpha=0.045, zorder=0)
    ax.axvline(10.5, color='#64748b', linewidth=0.8, linestyle='--')
axes[1,0].set_xlim(11,30)
axes[1,0].set_xticks([11,15,20,25,30])
fig.savefig(HERE/'epoch_curves.png', dpi=180, facecolor='white')
fig.savefig(HERE/'epoch_curves.svg', facecolor='white')
plt.close(fig)

rows = []
for label, *_ in series_spec:
    s = series[label]['statistics_epochs11to30']
    rows.append('| '+label+' | '+' | '.join(f'{s[key]:.5f}' for key in
                ['minimum','range','mean','population_stdev','bus_mean','bus_minimum'])+' |')
bn = series['BN raw']['statistics_epochs11to30']
ema = series['BN EMA 0.99']['statistics_epochs11to30']
gn = series['GN8 raw']['statistics_epochs11to30']
report = f'''# UNet exploratory stability screen

All three downloaded archives and their seal manifests match `screens-sealed-receipt.json`; every extracted metadata file also matches its manifest hash. Only JSON/JSONL/log metadata was extracted. No checkpoint was loaded or extracted. The seal records owned read-only staging, not benchmark-custodian sealing. Exact hashes, source filenames and epoch values are in [screen_report.json](screen_report.json).

The screen uses **256 identical training frames, 64 identical validation frames, seed 1, 30 epochs, 512x288 model input and native 1920x1080 validation**. Core mIoU averages sunshield, mirror and bus only. All runs use BATCH1, cosine LR with one warmup epoch, median-frequency weights and no augmentation. BN raw/EMA are two evaluation views of one training path; ACCUM4 and GN8 are separate paths. No test data was evaluated. Implementation commit: `1405a0ccc1bcc7cc5df602dcf0113e4122b544b8`, with PR187 prerequisite `ef756010d2ef9de8eda5308c72dae6ace8fd937d`.

![Unsmoothed actual epoch measurements](epoch_curves.png)

Statistics below use the prespecified **epochs 11–30**. SD is the population standard deviation of the 20 temporal values, not across seeds.

| Evaluation view | Core minimum | Core range | Core mean | Core SD | Bus mean | Bus minimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

EMA raises the BN core floor by {ema['minimum']-bn['minimum']:.5f} and reduces its range by {bn['range']-ema['range']:.5f}, with mean core mIoU higher by {ema['mean']-bn['mean']:.5f}. Its bus minimum improves, while its bus mean does not. The shared raw training path makes this a direct evaluation-weight comparison, without a second training run.

GN8 achieves a higher core minimum and mean, and better bus values. Its temporal SD ({gn['population_stdev']:.5f}) is slightly above BN raw ({bn['population_stdev']:.5f}) because the late-window curve still trends upward: core mIoU rises from {gn['epoch11']:.5f} at epoch 11 to {gn['epoch30']:.5f} at epoch 30 (linear slope {gn['linear_trend_per_epoch']:.5f} per epoch). This is a learning trend, not evidence of greater oscillatory instability; the actual unsmoothed curve should be read alongside SD. A linear detrending diagnostic gives GN SD {gn['detrended_population_stdev']:.5f}, but that post hoc diagnostic does not replace the prespecified gate.

ACCUM4 has {series['BN ACCUM4 raw']['optimizer_steps_total']} optimizer updates versus {series['BN raw']['optimizer_steps_total']} for ACCUM1. Equal epochs therefore do not imply equal optimizer steps, and accumulation does not repair BatchNorm statistics. The screen supports advancing EMA/GN for exact-recipe confirmation; it does not establish a full-recipe winner, multi-seed stability, small-class recovery, or a PPO/R2P result.

At the execution-owner handoff, native-input BN+EMA confirmation was running and a second GPU was being provisioned for GN confirmation. These are ongoing runs, not results in this report. No full-recipe confirmation has been claimed. Frozen model and final paired-render evaluation choices must follow independent selection rules.

Precision qualification: source `TF32=False` is a nominal knob, not an explicit cuDNN disable. The source inherits backend defaults; a fresh Torch2.11+cu128 cloud probe confirmed matmul TF32 false, cuDNN TF32 true and benchmark false with no NVIDIA override. These historical training/validation results must not be called fully TF32-disabled. Exact checkpoint verification must replay the observed source backend; any final all-false TF32 test is a separate frozen numerical contract.
'''
(HERE/'screen_report.md').write_text(report, encoding='utf-8')
print(json.dumps({label: data['statistics_epochs11to30'] for label,data in series.items()}, indent=2))
print('Wrote verified metadata, screen_report.md, screen_report.json, epoch_curves.png and epoch_curves.svg')
