#!/usr/bin/env python3
"""
YOLO26n vehicle-detection training script (4-class: Car, Truck, Bus, Motorcycle).

Prepared only: this script is not executed automatically. Run it manually with:

    cd "D:\\Projects\\Accident detection\\AI-Smart-Accident-Detection-System"
    .\\venv\\Scripts\\python.exe train_yolo26n.py

It reads the validated full_yolo_dataset through
configs/yolo26n_vehicle_4class_full.yaml, fine-tunes pretrained yolo26n.pt
weights, and writes runs, checkpoints, plots, and validation metrics under the
project's runs directory. It never modifies dataset images, labels, or YAML
files.

Fresh training:
    .\\venv\\Scripts\\python.exe train_yolo26n.py

Resume an interrupted run from its last.pt checkpoint:
    .\\venv\\Scripts\\python.exe train_yolo26n.py --resume
"""

import argparse
import os
import sys
import traceback

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System'

WEIGHTS_PATH = os.path.join(PROJECT_DIR, 'yolo26n.pt')          # pretrained weights
DATA_CONFIG = os.path.join(PROJECT_DIR, 'configs',
                           'yolo26n_vehicle_4class_full.yaml')  # dataset config

IMGSZ = 640          # training image size
BATCH = 2            # small batch: RTX 3050 4 GB constraint
EPOCHS = 100
PATIENCE = 20        # early stopping patience
DEVICE = '0'         # first CUDA device
WORKERS = 2          # DataLoader workers (Windows-safe)
AMP = True           # mixed-precision training
CACHE = False        # do not cache images in RAM/disk
EXPERIMENT_NAME = 'yolo26n_vehicle_4class'
PROJECT_RUNS_DIR = os.path.join(PROJECT_DIR, 'runs', 'detect')  # results root
SEED = 0
RESUME = False

# Resume handling: fresh runs start from pretrained weights; resume mode loads
# this checkpoint only (never best.pt) and passes resume=True to Ultralytics.
# Resolves to runs/detect/yolo26n_vehicle_4class/weights/last.pt.
RESUME_CHECKPOINT = os.path.join(PROJECT_RUNS_DIR, EXPERIMENT_NAME,
                                 'weights', 'last.pt')

# Reproducibility: pin the intended augmentation settings so an Ultralytics
# upgrade cannot silently change them. Optimizer/LR selection stays
# optimizer='auto' and therefore follows the installed Ultralytics version.
MOSAIC = 1.0
CLOSE_MOSAIC = 10
FLIPLR = 0.5

# Disk-space preflight thresholds for the dataset drive (project drive D:).
MIN_FREE_GB_WARN = 25.0
MIN_FREE_GB_FAIL = 5.0

EXPECTED_CLASSES = ['Car', 'Truck', 'Bus', 'Motorcycle']


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------


def fail(message):
    print(f'[ERROR] {message}')
    sys.exit(1)


def check_environment():
    """Verify torch, CUDA device, Ultralytics, weights, and dataset config."""
    print('=' * 80)
    print('YOLO26n VEHICLE DETECTION - TRAINING PREPARATION')
    print('=' * 80)

    try:
        import torch
    except ImportError:
        fail('PyTorch is not installed in the active environment.')
    try:
        from ultralytics import YOLO  # noqa: F401
        import ultralytics
        print(f'[OK] ultralytics {ultralytics.__version__}')
    except ImportError:
        fail('ultralytics is not installed in the active environment.')

    print(f'[OK] torch {torch.__version__}')

    if not torch.cuda.is_available():
        fail('CUDA is not available. This script is configured for DEVICE=0 '
             '(NVIDIA RTX 3050). Install/verify the CUDA-enabled torch build, '
             'or change DEVICE to "cpu" deliberately.')
    device_count = torch.cuda.device_count()
    if device_count < 1:
        fail('torch.cuda.device_count() reports no CUDA devices.')
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f'[OK] CUDA device 0: {props.name} '
          f'({vram_gb:.1f} GB VRAM, CUDA {torch.version.cuda})')
    if vram_gb < 4.0:
        print('[WARN] Less than 4 GB VRAM detected. Batch size 2 with AMP at '
              'imgsz 640 is the intended fit for an RTX 3050 4 GB; if you hit '
              'CUDA out-of-memory, reduce BATCH to 1 before anything else.')

    if not os.path.isfile(WEIGHTS_PATH):
        fail(f'Pretrained weights not found: {WEIGHTS_PATH}')
    size_mb = os.path.getsize(WEIGHTS_PATH) / (1024 * 1024)
    if size_mb < 1:
        fail(f'Weights file looks truncated/empty ({size_mb:.2f} MB): '
             f'{WEIGHTS_PATH}')
    print(f'[OK] pretrained weights: {WEIGHTS_PATH} ({size_mb:.1f} MB)')

    check_dataset_config()

    check_disk_space()

    os.makedirs(PROJECT_RUNS_DIR, exist_ok=True)
    print(f'[OK] results directory ready: {PROJECT_RUNS_DIR}')
    print()


def check_disk_space():
    """Warn (or stop) if the dataset drive is low on free space."""
    import shutil
    usage = shutil.disk_usage(PROJECT_DIR)
    free_gb = usage.free / (1024 ** 3)
    print(f'[OK] free disk space on {PROJECT_DIR[:2]}: {free_gb:.1f} GB of '
          f'{usage.total / (1024 ** 3):.1f} GB total')
    if free_gb < MIN_FREE_GB_FAIL:
        fail(f'Only {free_gb:.1f} GB free on the dataset drive; checkpoints '
             f'and plots cannot be written safely. Free space and retry.')
    if free_gb < MIN_FREE_GB_WARN:
        print(f'[WARN] Only {free_gb:.1f} GB free on the dataset drive. Long '
              f'runs write checkpoints and plots continuously; consider '
              f'freeing space before training.')


def check_dataset_config():
    """Validate the dataset YAML and resolve its image directories read-only."""
    if not os.path.isfile(DATA_CONFIG):
        fail(f'Dataset config not found: {DATA_CONFIG}')

    try:
        import yaml
        with open(DATA_CONFIG, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
    except Exception as exc:
        fail(f'Could not parse dataset config {DATA_CONFIG}: {exc}')

    for key in ('path', 'train', 'val', 'names'):
        if key not in cfg:
            fail(f'Dataset config is missing required key "{key}": {DATA_CONFIG}')

    names = cfg['names']
    if isinstance(names, dict):
        ids = sorted(int(k) for k in names)
        ordered = [names[k] for k in ids]
    else:
        ids = list(range(len(names)))
        ordered = list(names)
    if ordered != EXPECTED_CLASSES:
        fail(f'Unexpected class list in {DATA_CONFIG}: {ordered} '
             f'(expected {EXPECTED_CLASSES})')

    dataset_root = cfg['path']
    train_dir = os.path.join(dataset_root, cfg['train'])
    val_dir = os.path.join(dataset_root, cfg['val'])
    for role, directory in (('train', train_dir), ('val', val_dir)):
        if not os.path.isdir(directory):
            fail(f'{role} image directory from dataset config does not exist: '
                 f'{directory}')
    print(f'[OK] dataset config: {DATA_CONFIG}')
    class_listing = ', '.join(f'{i}:{n}' for i, n in zip(ids, ordered))
    print(f'[OK] classes ({len(ids)}): {class_listing}')
    print(f'[OK] train images dir: {train_dir}')
    print(f'[OK] val images dir:   {val_dir}')


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def run_training():
    from ultralytics import YOLO

    if RESUME:
        print(f'[START] resume mode: loading checkpoint {RESUME_CHECKPOINT}')
        model = YOLO(RESUME_CHECKPOINT)
    else:
        print(f'[START] loading pretrained model: {WEIGHTS_PATH}')
        model = YOLO(WEIGHTS_PATH)

    train_kwargs = dict(
        data=DATA_CONFIG,
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=EPOCHS,
        patience=PATIENCE,
        device=DEVICE,
        workers=WORKERS,
        amp=AMP,
        cache=CACHE,
        project=PROJECT_RUNS_DIR,
        name=EXPERIMENT_NAME,
        seed=SEED,
        mosaic=MOSAIC,       # pinned augmentation settings (reproducibility)
        close_mosaic=CLOSE_MOSAIC,
        fliplr=FLIPLR,
        optimizer='auto',    # LR/optimizer selection follows installed Ultralytics
        plots=True,       # save training curves and metric plots
        val=True,         # run validation during/after training
        verbose=True,
        # Fresh runs never overwrite earlier outputs; resume mode reuses the
        # existing run directory so Ultralytics continues from last.pt.
        exist_ok=(True if RESUME else False),
        resume=RESUME,
    )

    print('[START] training with the following settings:')
    for key in ('data', 'imgsz', 'batch', 'epochs', 'patience', 'device',
                'workers', 'amp', 'cache', 'project', 'name', 'mosaic',
                'close_mosaic', 'fliplr', 'optimizer', 'resume', 'exist_ok'):
        print(f'    {key:<13} = {train_kwargs[key]}')
    print()

    results = model.train(**train_kwargs)
    return model, results


def report_results(model, results):
    print()
    print('=' * 80)
    print('TRAINING COMPLETE')
    print('=' * 80)
    save_dir = getattr(getattr(model, 'trainer', None), 'save_dir', None)
    if save_dir:
        print(f'Run directory : {save_dir}')
        for artifact in ('weights/best.pt', 'weights/last.pt',
                         'results.csv', 'confusion_matrix.png',
                         'results.png', 'val_batch0_pred.jpg'):
            path = os.path.join(str(save_dir), artifact)
            print(f'  {"[OK] " if os.path.exists(path) else "[--] "}{path}')

    metrics = getattr(results, 'box', None)
    if metrics is not None:
        for name in ('mp', 'mr', 'map50', 'map'):
            try:
                value = getattr(metrics, name)
                print(f'{name:<8}: {float(value):.4f}')
            except Exception:
                pass
    print('Validation metrics and plots are also summarized in results.csv '
          'inside the run directory.')


def main():
    parser = argparse.ArgumentParser(
        description='Train YOLO26n vehicle detection (4 classes).')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help=f'Override epoch count (default {EPOCHS}).')
    parser.add_argument('--batch', type=int, default=BATCH,
                        help=f'Override batch size (default {BATCH}).')
    parser.add_argument('--device', default=DEVICE,
                        help=f'Override device (default "{DEVICE}").')
    parser.add_argument('--resume', action='store_true',
                        help=f'Resume the interrupted run from {RESUME_CHECKPOINT} '
                             f'instead of starting from pretrained weights.')
    args = parser.parse_args()

    globals()['EPOCHS'] = args.epochs
    globals()['BATCH'] = args.batch
    globals()['DEVICE'] = args.device
    globals()['RESUME'] = args.resume

    if args.resume:
        if not os.path.isfile(RESUME_CHECKPOINT):
            fail(f'--resume requested but checkpoint not found: '
                 f'{RESUME_CHECKPOINT}. Refusing to start a fresh run; '
                 f'run without --resume to train from pretrained weights.')
        size_mb = os.path.getsize(RESUME_CHECKPOINT) / (1024 * 1024)
        if size_mb < 1:
            fail(f'Resume checkpoint looks truncated/empty ({size_mb:.2f} MB): '
                 f'{RESUME_CHECKPOINT}')
        print(f'[OK] resume checkpoint present: {RESUME_CHECKPOINT} '
              f'({size_mb:.1f} MB)')

    try:
        check_environment()
        model, results = run_training()
        report_results(model, results)
    except KeyboardInterrupt:
        print('\n[STOP] Training interrupted by user. Checkpoints written so '
              'far remain under the run directory.')
        sys.exit(130)
    except Exception as exc:
        print(f'\n[ERROR] Training failed: {exc}')
        if 'out of memory' in str(exc).lower() or \
                'outofmemory' in type(exc).__name__.lower():
            print('[HINT] CUDA out-of-memory detected. Keep AMP enabled and '
                  'reduce the batch size first (e.g. --batch 1); lowering '
                  'imgsz is the next lever. The original exception and full '
                  'traceback follow unchanged.')
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
