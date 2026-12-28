#!/usr/bin/env python3
"""
Isolated YOLO26n one-epoch GPU benchmark on the existing pilot dataset.

Methodology is copied from benchmark_yolo26s.py (fixed normalized-path
preflight, timed single epoch, CUDA peak-memory stats, JSON + markdown
reports). Differences are the model weights (yolo26n.pt), a YOLO26n-specific
run directory name, and an additional timed validation pass that measures
inference throughput on the pilot val split.

Prepared only: not executed automatically. Run manually with:

    cd "D:\\Projects\\Accident detection\\AI-Smart-Accident-Detection-System"
    .\\venv\\Scripts\\python.exe benchmark_yolo26n.py
"""

import json
import math
import os
import sys
import time
import traceback

PROJECT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System'

WEIGHTS_PATH = os.path.join(PROJECT_DIR, 'yolo26n.pt')
# The pilot dataset YAML is model-agnostic (path/train/val/names only), so the
# existing 4-class pilot config is reused verbatim; no temporary YOLO26n
# pilot YAML is needed.
DATA_CONFIG = os.path.join(PROJECT_DIR, 'configs',
                           'yolo26s_vehicle_4class_pilot.yaml')

IMGSZ = 640
BATCH = 2
WORKERS = 2
AMP = True
CACHE = False
DEVICE = '0'
EPOCHS = 1
BENCHMARK_RUNS_DIR = os.path.join(PROJECT_DIR, 'runs', 'benchmark')
EXPERIMENT_NAME = 'yolo26n_pilot_one_epoch'   # unique, disjoint from 26s runs

EXPECTED_CLASSES = ['Car', 'Truck', 'Bus', 'Motorcycle']


def fail(message):
    print(f'[ERROR] {message}')
    sys.exit(1)


def count_images(directory):
    if not os.path.isdir(directory):
        return -1
    return sum(1 for name in os.listdir(directory)
               if name.lower().endswith('.jpg'))


def check_environment(train_dir, val_dir):
    print('=' * 80)
    print('YOLO26n PILOT BENCHMARK (BATCH 2 / WORKERS 2) - PREPARATION')
    print('=' * 80)
    try:
        import torch
    except ImportError:
        fail('PyTorch is not installed in the active environment.')
    try:
        import ultralytics
        print(f'[OK] ultralytics {ultralytics.__version__}')
    except ImportError:
        fail('ultralytics is not installed in the active environment.')
    print(f'[OK] torch {torch.__version__}')
    if not torch.cuda.is_available():
        fail('CUDA is not available; this benchmark requires DEVICE=0.')
    props = torch.cuda.get_device_properties(0)
    print(f'[OK] CUDA device 0: {props.name} '
          f'({props.total_memory / (1024 ** 3):.1f} GB VRAM, '
          f'CUDA {torch.version.cuda})')
    free_mb, total_mb = torch.cuda.mem_get_info()
    print(f'[OK] free VRAM now: {free_mb / (1024 ** 2):.0f} MB of '
          f'{total_mb / (1024 ** 2):.0f} MB')

    if not os.path.isfile(WEIGHTS_PATH):
        fail(f'Pretrained weights not found: {WEIGHTS_PATH}')
    print(f'[OK] pretrained weights: {WEIGHTS_PATH} '
          f'({os.path.getsize(WEIGHTS_PATH) / (1024 * 1024):.1f} MB)')

    if not os.path.isfile(DATA_CONFIG):
        fail(f'Benchmark dataset config not found: {DATA_CONFIG}')
    try:
        import yaml
        with open(DATA_CONFIG, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
    except Exception as exc:
        fail(f'Could not parse benchmark dataset config {DATA_CONFIG}: {exc}')
    for key in ('path', 'train', 'val', 'names'):
        if key not in cfg:
            fail(f'Benchmark dataset config missing key "{key}".')
    names = cfg['names']
    ordered = [names[k] for k in sorted(int(k) for k in names)] \
        if isinstance(names, dict) else list(names)
    if ordered != EXPECTED_CLASSES:
        fail(f'Unexpected class list: {ordered}')
    # Compare normalized paths: os.path.join keeps the YAML's forward slashes.
    resolved_train = os.path.normpath(os.path.join(cfg['path'], cfg['train']))
    resolved_val = os.path.normpath(os.path.join(cfg['path'], cfg['val']))
    expected_train = os.path.normpath(train_dir)
    expected_val = os.path.normpath(val_dir)
    if resolved_train != expected_train or resolved_val != expected_val:
        fail('Benchmark dataset config paths do not resolve to the pilot '
             f'dataset directories ({resolved_train}, {resolved_val}).')
    for role, directory in (('train', resolved_train), ('val', resolved_val)):
        if not os.path.isdir(directory):
            fail(f'{role} image directory does not exist: {directory}')
    print(f'[OK] benchmark dataset config: {DATA_CONFIG}')
    print(f'[OK] train images dir: {resolved_train}')
    print(f'[OK] val images dir:   {resolved_val}')

    os.makedirs(BENCHMARK_RUNS_DIR, exist_ok=True)
    print(f'[OK] benchmark results directory ready: {BENCHMARK_RUNS_DIR}')
    print()


def collect_metrics(results):
    metrics = {}
    box = getattr(results, 'box', None)
    if box is None:
        return metrics
    for key in ('mp', 'mr', 'map50', 'map'):
        try:
            metrics[key] = float(getattr(box, key))
        except Exception:
            pass
    try:
        ap_values = [float(v) for v in box.ap]
        class_ids = [int(v) for v in box.ap_class_index]
        per_class = {}
        for cls_id, ap in zip(class_ids, ap_values):
            label = EXPECTED_CLASSES[cls_id] if 0 <= cls_id < 4 \
                else f'class_{cls_id}'
            per_class[label] = round(ap, 4)
        metrics['per_class_ap50_95'] = per_class
    except Exception:
        pass
    return metrics


def write_reports(save_dir, payload):
    os.makedirs(save_dir, exist_ok=True)
    json_path = os.path.join(save_dir, 'benchmark_metrics.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    lines = [
        '# YOLO26n Pilot Benchmark Report (batch 2 / workers 2)',
        '',
        f"- Weights: {payload['weights']}",
        f"- Dataset config: {payload['dataset_config']}",
        f"- Train images: {payload['train_images']}",
        f"- Val images: {payload['val_images']}",
        f"- Settings: imgsz={payload['imgsz']}, batch={payload['batch']}, "
        f"workers={payload['workers']}, amp={payload['amp']}, "
        f"epochs={payload['epochs']}, device={payload['device']}",
        '',
        '## Timing (training)',
        f"- Training wall clock: {payload['train_seconds']:.1f} s",
        f"- Expected iterations: {payload['expected_iterations']}",
        f"- Seconds per iteration: {payload['seconds_per_iteration']:.3f}",
        f"- Images per second (training): {payload['images_per_second']:.2f}",
        '',
        '## Timing (inference / validation pass)',
        f"- Timed validation wall clock: {payload['val_seconds']:.1f} s",
        f"- Validation images: {payload['val_images']}",
        f"- Images per second (inference): "
        f"{payload['val_images_per_second']:.2f}",
        f"- Mean latency per validation image: "
        f"{payload['val_ms_per_image']:.1f} ms",
        '',
        '## GPU memory',
        f"- Peak allocated: {payload['gpu_peak_allocated_mb']:.0f} MB",
        f"- Peak reserved: {payload['gpu_peak_reserved_mb']:.0f} MB",
        f"- Total VRAM: {payload['gpu_total_vram_mb']:.0f} MB",
        '',
        '## Validation metrics (timed pass, small pilot val split)',
    ]
    for key in ('mp', 'mr', 'map50', 'map'):
        if key in payload['validation_metrics']:
            lines.append(f'- {key}: {payload["validation_metrics"][key]:.4f}')
    per_class = payload['validation_metrics'].get('per_class_ap50_95')
    if per_class:
        lines.append('- Per-class AP@0.5:0.95:')
        for name, ap in per_class.items():
            lines.append(f'    - {name}: {ap:.4f}')
    lines.append('')
    lines.append('Hardware benchmark only: metrics come from the small pilot '
                 'val split after a single epoch.')
    lines.append('')
    report_path = os.path.join(save_dir, 'benchmark_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return json_path, report_path


def run_benchmark():
    import torch
    from ultralytics import YOLO

    dataset_root = os.path.join(PROJECT_DIR, 'pilot_yolo_dataset')
    train_dir = os.path.join(dataset_root, 'images', 'train')
    val_dir = os.path.join(dataset_root, 'images', 'val')
    check_environment(train_dir, val_dir)

    train_images = count_images(train_dir)
    val_images = count_images(val_dir)
    if train_images <= 0 or val_images <= 0:
        fail('Pilot train/val image directories are empty or missing.')
    expected_iterations = math.ceil(train_images / BATCH)

    print('[START] loading pretrained model...')
    model = YOLO(WEIGHTS_PATH)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f'[START] benchmark training: 1 epoch over {train_images} pilot '
          f'images (~{expected_iterations} iterations at batch {BATCH})...')
    started = time.perf_counter()
    results = model.train(
        data=DATA_CONFIG,
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=EPOCHS,
        device=DEVICE,
        workers=WORKERS,
        amp=AMP,
        cache=CACHE,
        project=BENCHMARK_RUNS_DIR,
        name=EXPERIMENT_NAME,
        plots=True,
        val=True,
        verbose=True,
        exist_ok=False,
        seed=0,
    )
    train_seconds = time.perf_counter() - started

    # Timed inference pass over the pilot val split with the trained model.
    print(f'[START] timed validation pass over {val_images} pilot images...')
    val_started = time.perf_counter()
    val_results = model.val(
        data=DATA_CONFIG,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=False,
        verbose=True,
    )
    val_seconds = time.perf_counter() - val_started
    torch.cuda.synchronize()

    peak_allocated_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory \
        / (1024 ** 2)

    validation_metrics = collect_metrics(val_results)
    save_dir = str(getattr(getattr(model, 'trainer', None), 'save_dir',
                           BENCHMARK_RUNS_DIR))
    payload = {
        'weights': WEIGHTS_PATH,
        'dataset_config': DATA_CONFIG,
        'train_images': train_images,
        'val_images': val_images,
        'imgsz': IMGSZ,
        'batch': BATCH,
        'workers': WORKERS,
        'amp': AMP,
        'cache': CACHE,
        'epochs': EPOCHS,
        'device': DEVICE,
        'expected_iterations': expected_iterations,
        'train_seconds': round(train_seconds, 2),
        'seconds_per_iteration': round(train_seconds / expected_iterations, 4),
        'images_per_second': round(train_images / train_seconds, 2),
        'val_seconds': round(val_seconds, 2),
        'val_images_per_second': round(val_images / val_seconds, 2),
        'val_ms_per_image': round(1000.0 * val_seconds / val_images, 1),
        'gpu_peak_allocated_mb': round(peak_allocated_mb, 1),
        'gpu_peak_reserved_mb': round(peak_reserved_mb, 1),
        'gpu_total_vram_mb': round(total_vram_mb, 1),
        'validation_metrics': validation_metrics,
        'save_dir': save_dir,
    }
    json_path, report_path = write_reports(save_dir, payload)

    print()
    print('=' * 80)
    print('YOLO26n BENCHMARK COMPLETE')
    print('=' * 80)
    print(f"Train images        : {train_images}")
    print(f"Expected iterations : {expected_iterations}")
    print(f"Training time       : {train_seconds:.1f} s")
    print(f"Seconds / iteration : "
          f"{train_seconds / expected_iterations:.3f}")
    print(f"Images / second     : {train_images / train_seconds:.2f} (train)")
    print(f"Validation time     : {val_seconds:.1f} s")
    print(f"Images / second     : {val_images / val_seconds:.2f} (inference)")
    print(f"Peak allocated VRAM : {peak_allocated_mb:.0f} MB")
    print(f"Peak reserved VRAM  : {peak_reserved_mb:.0f} MB")
    print(f"Run directory       : {save_dir}")
    print(f"Metrics JSON        : {json_path}")
    print(f"Markdown report     : {report_path}")
    for key in ('mp', 'mr', 'map50', 'map'):
        if key in validation_metrics:
            print(f"{key:<5}               : {validation_metrics[key]:.4f}")
    print('=' * 80)


def main():
    try:
        run_benchmark()
    except KeyboardInterrupt:
        print('\n[STOP] Benchmark interrupted by user.')
        sys.exit(130)
    except MemoryError as exc:
        print(f'\n[ERROR] CUDA/system out-of-memory during benchmark: {exc}')
        traceback.print_exc()
        sys.exit(2)
    except Exception as exc:
        if 'outofmemory' in type(exc).__name__.lower() or \
                'out of memory' in str(exc).lower():
            print('\n[ERROR] CUDA out-of-memory during YOLO26n benchmark.')
        else:
            print(f'\n[ERROR] Benchmark failed: {exc}')
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
