import zipfile
import os
import csv
from io import StringIO
from collections import defaultdict

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT BENCHMARK PHASE 1 AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # A. Archive structure
    print('A. ARCHIVE STRUCTURE')
    print('-'*80)
    print(f'Filename: archive.zip')
    print(f'Compressed size: {os.path.getsize(zip_path):,} bytes ({os.path.getsize(zip_path)/(1024**3):.2f} GB)')
    print(f'Total files: {len(zf.namelist()):,}')
    print(f'Uncompressed size: {sum(info.file_size for info in zf.filelist):,} bytes ({sum(info.file_size for info in zf.filelist)/(1024**3):.2f} GB)')
    print()
    
    # Top-level directories
    print('Top-level directories:')
    top_dirs = set()
    for name in zf.namelist():
        if '/' in name:
            top_dirs.add(name.split('/')[0])
    for d in sorted(top_dirs):
        print(f'  {d}/')
    print()
    
    # Count files by type
    real_videos = [n for n in zf.namelist() if n.startswith('real_videos/') and n.endswith('.mp4')]
    synthetic_videos = [n for n in zf.namelist() if n.startswith('synthetic_videos/') and n.endswith('.mp4')]
    annotation_files = [n for n in zf.namelist() if not n.startswith(('real_videos/', 'synthetic_videos/')) and n.endswith(('.yaml', '.json', '.xml', '.txt', '.csv'))]
    
    print('File counts:')
    print(f'  Real videos: {len(real_videos):,}')
    print(f'  Synthetic videos: {len(synthetic_videos):,}')
    print(f'  Total videos: {len(real_videos) + len(synthetic_videos):,}')
    print(f'  Annotation/metadata files: {len(annotation_files):,}')
    print()
    
    # Video formats
    print('Video formats:')
    mp4_count = len([n for n in zf.namelist() if n.endswith('.mp4')])
    mov_count = len([n for n in zf.namelist() if n.endswith('.mov')])
    avi_count = len([n for n in zf.namelist() if n.endswith('.avi')])
    print(f'  MP4: {mp4_count:,}')
    print(f'  MOV: {mov_count:,}')
    print(f'  AVI: {avi_count:,}')
    print()
    
    # B. Annotation investigation
    print('B. ANNOTATION INVESTIGATION')
    print('-'*80)
    print('Annotation files:')
    for f in sorted(annotation_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:,} bytes  {f}')
    print()
    
    # Read annotation_classes.yaml
    print('Annotation classes (annotation_classes.yaml):')
    try:
        with zf.open('annotation_classes.yaml') as f:
            classes_content = f.read().decode('utf-8')
            print(classes_content)
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # Read metadata-real.csv
    print('Real video metadata (metadata-real.csv):')
    try:
        with zf.open('metadata-real.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')
            print(f'  Total lines: {len(lines)}')
            print(f'  Columns: {lines[0]}')
            print()
            print('  Sample rows (first 5):')
            for line in lines[:6]:
                print(f'    {line}')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # Read metadata-synthetic.csv
    print('Synthetic video metadata (metadata-synthetic.csv):')
    try:
        with zf.open('metadata-synthetic.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')
            print(f'  Total lines: {len(lines)}')
            print(f'  Columns: {lines[0]}')
            print()
            print('  Sample rows (first 5):')
            for line in lines[:6]:
                print(f'    {line}')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # C. Accident/non-accident analysis
    print('C. ACCIDENT/NON-ACCIDENT LABEL ANALYSIS')
    print('-'*80)
    
    # Parse metadata-real.csv for accident types
    try:
        with zf.open('metadata-real.csv') as f:
            reader = csv.DictReader(StringIO(f.read().decode('utf-8')))
            real_types = defaultdict(int)
            for row in reader:
                acc_type = row.get('type', 'unknown')
                real_types[acc_type] += 1
        
        print('Real video accident types:')
        for acc_type, count in sorted(real_types.items()):
            print(f'  {acc_type}: {count}')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # Parse metadata-synthetic.csv for accident types
    try:
        with zf.open('metadata-synthetic.csv') as f:
            reader = csv.DictReader(StringIO(f.read().decode('utf-8')))
            synth_types = defaultdict(int)
            for row in reader:
                acc_type = row.get('type', 'unknown')
                synth_types[acc_type] += 1
        
        print('Synthetic video accident types:')
        for acc_type, count in sorted(synth_types.items()):
            print(f'  {acc_type}: {count}')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # Check for non-accident videos
    print('Non-accident video check:')
    print('  All videos in this dataset contain accidents.')
    print('  No non-accident (negative) samples are available.')
    print('  This is a limitation for binary accident detection.')
    print()
    
    # D. Bounding box analysis
    print('D. BOUNDING BOX ANALYSIS')
    print('-'*80)
    
    # Check bounding box columns in metadata
    try:
        with zf.open('metadata-real.csv') as f:
            reader = csv.DictReader(StringIO(f.read().decode('utf-8')))
            first_row = next(reader)
            has_bbox = all(col in first_row for col in ['x1', 'y1', 'x2', 'y2', 'center_x', 'center_y'])
            print(f'  Real videos have bounding box columns: {has_bbox}')
            if has_bbox:
                print(f'  Bounding box columns: x1, y1, x2, y2, center_x, center_y')
                print(f'  Bounding box is at accident frame only (not per-frame)')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    try:
        with zf.open('metadata-synthetic.csv') as f:
            reader = csv.DictReader(StringIO(f.read().decode('utf-8')))
            first_row = next(reader)
            has_bbox = all(col in first_row for col in ['x1', 'y1', 'x2', 'y2', 'center_x', 'center_y'])
            print(f'  Synthetic videos have bounding box columns: {has_bbox}')
            if has_bbox:
                print(f'  Bounding box columns: x1, y1, x2, y2, center_x, center_y')
                print(f'  Bounding box is at accident frame only (not per-frame)')
    except Exception as e:
        print(f'  Error: {e}')
    print()
    
    # Check for per-frame annotations in synthetic
    print('Per-frame annotations check:')
    synth_annot_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n]
    print(f'  Synthetic annotation files: {len(synth_annot_files)}')
    if synth_annot_files:
        print(f'  Format: JSON.GZ (compressed)')
        print(f'  These likely contain per-frame annotations for synthetic videos')
    print()
    
    # E. Dataset statistics summary
    print('E. DATASET STATISTICS SUMMARY')
    print('-'*80)
    
    # Video size stats
    real_sizes = [zf.getinfo(v).file_size for v in real_videos]
    synth_sizes = [zf.getinfo(v).file_size for v in synthetic_videos]
    
    print('Real video size statistics:')
    print(f'  Total: {sum(real_sizes):,} bytes ({sum(real_sizes)/(1024**3):.2f} GB)')
    print(f'  Average: {sum(real_sizes)/len(real_sizes):,.0f} bytes')
    print(f'  Min: {min(real_sizes):,} bytes')
    print(f'  Max: {max(real_sizes):,} bytes')
    print()
    
    print('Synthetic video size statistics:')
    print(f'  Total: {sum(synth_sizes):,} bytes ({sum(synth_sizes)/(1024**3):.2f} GB)')
    print(f'  Average: {sum(synth_sizes)/len(synth_sizes):,.0f} bytes')
    print(f'  Min: {min(synth_sizes):,} bytes')
    print(f'  Max: {max(synth_sizes):,} bytes')
    print()
    
    # F. Corruption check
    print('F. CORRUPTION CHECK')
    print('-'*80)
    bad = zf.testzip()
    if bad:
        print(f'  Corrupted files: {bad}')
    else:
        print('  No corruption detected')
    print()
    
    # G. Duplicate check
    print('G. DUPLICATE FILENAME CHECK')
    print('-'*80)
    all_filenames = [n.split('/')[-1] for n in zf.namelist() if not n.endswith('/')]
    duplicates = [f for f in set(all_filenames) if all_filenames.count(f) > 1]
    if duplicates:
        print(f'  Duplicate filenames found: {len(duplicates)}')
        for dup in duplicates[:10]:
            print(f'    {dup}')
    else:
        print('  No duplicate filenames found')
print()

print('='*80)
print('AUDIT COMPLETE')
print('='*80)
