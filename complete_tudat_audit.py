import zipfile
import os
import json
from collections import defaultdict

base = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act'

print('='*80)
print('TU-DAT COMPLETE DATASET AUDIT')
print('='*80)
print()

# 1. List all files in datasets/act
print('FILES IN datasets/act DIRECTORY:')
print('-'*80)
for item in os.listdir(base):
    item_path = os.path.join(base, item)
    if os.path.isfile(item_path):
        size = os.path.getsize(item_path)
        print(f'  FILE: {item} ({size:,} bytes, {size/(1024**3):.2f} GB)')
    elif os.path.isdir(item_path):
        print(f'  DIR:  {item}/')
print()

# 2. Inspect TU-DAT ZIP
tudat_zip = os.path.join(base, 'TU-DAT-20261226T121938Z-1-001.zip')
print('TU-DAT ZIP STRUCTURE:')
print('-'*80)
with zipfile.ZipFile(tudat_zip, 'r') as zf:
    print(f'  Total files: {len(zf.namelist())}')
    print(f'  Uncompressed size: {sum(info.file_size for info in zf.filelist):,} bytes')
    print()
    
    # Directory structure
    dirs = set()
    for name in zf.namelist():
        if '/' in name:
            parts = name.split('/')
            for i in range(len(parts)):
                if parts[i]:
                    dirs.add('/'.join(parts[:i+1]))
    
    print('  Directories:')
    for d in sorted(dirs):
        print(f'    {d}/')
    print()
    
    # Count by folder
    folder_counts = defaultdict(int)
    folder_mp4 = defaultdict(int)
    folder_mov = defaultdict(int)
    
    for name in zf.namelist():
        if name.endswith('/'):
            continue
        folder = '/'.join(name.split('/')[:-1])
        folder_counts[folder] += 1
        if name.endswith('.mp4'):
            folder_mp4[folder] += 1
        elif name.endswith('.mov'):
            folder_mov[folder] += 1
    
    print('  Files by folder:')
    for folder in sorted(folder_counts.keys()):
        print(f'    {folder}/')
        print(f'      Total: {folder_counts[folder]}, MP4: {folder_mp4[folder]}, MOV: {folder_mov[folder]}')
    print()
    
    # List all videos
    print('  All video files:')
    videos = [n for n in zf.namelist() if n.endswith(('.mp4', '.mov'))]
    for v in sorted(videos):
        info = zf.getinfo(v)
        print(f'    {info.file_size:>12,} bytes  {v}')
print()

# 3. Inspect annotations.zip
annot_zip = os.path.join(base, 'annotations.zip')
print('ANNOTATIONS.ZIP STRUCTURE:')
print('-'*80)
with zipfile.ZipFile(annot_zip, 'r') as zf:
    print(f'  Total files: {len(zf.namelist())}')
    for name in zf.namelist():
        info = zf.getinfo(name)
        print(f'    {info.file_size:>12,} bytes  {name}')
print()

# 4. Read annotation JSON
print('ANNOTATION JSON ANALYSIS:')
print('-'*80)
with zipfile.ZipFile(annot_zip, 'r') as zf:
    with zf.open('annotations/all_annotations.json') as f:
        data = json.load(f)
        annotations = data['annotations']
        
        print(f'  Total annotation records: {len(annotations)}')
        print()
        
        # Count by label
        label_counts = defaultdict(int)
        for ann in annotations:
            label = ann.get('label', 'unknown')
            label_counts[label] += 1
        
        print('  Records by label:')
        for label, count in sorted(label_counts.items()):
            print(f'    {label}: {count}')
        print()
        
        # Check impact detection
        impact_true = sum(1 for ann in annotations if ann.get('impact_detection', {}).get('impact_detected') == True)
        impact_false = sum(1 for ann in annotations if ann.get('impact_detection', {}).get('impact_detected') == False)
        print(f'  Impact detection true: {impact_true}')
        print(f'  Impact detection false: {impact_false}')
        print()
        
        # Check events
        total_events = sum(len(ann.get('events', [])) for ann in annotations)
        print(f'  Total events: {total_events}')
        
        # Check event types
        event_types = defaultdict(int)
        for ann in annotations:
            for event in ann.get('events', []):
                event_type = event.get('type', 'unknown')
                event_types[event_type] += 1
        
        print('  Event types:')
        for etype, count in sorted(event_types.items()):
            print(f'    {etype}: {count}')
        print()
        
        # Show sample annotation structure
        print('  Sample annotation structure (first record):')
        sample = annotations[0]
        for key in sorted(sample.keys()):
            value = sample[key]
            if isinstance(value, dict):
                print(f'    {key}: <dict with keys: {list(value.keys())}>')
            elif isinstance(value, list):
                print(f'    {key}: <list with {len(value)} items>')
            else:
                print(f'    {key}: {value}')
print()

# 5. Check archive.zip (likely ACCIDENT Benchmark)
archive_zip = os.path.join(base, 'archive.zip')
if os.path.exists(archive_zip):
    print('ARCHIVE.ZIP (likely ACCIDENT Benchmark):')
    print('-'*80)
    with zipfile.ZipFile(archive_zip, 'r') as zf:
        print(f'  Total files: {len(zf.namelist())}')
        print(f'  Size: {os.path.getsize(archive_zip):,} bytes ({os.path.getsize(archive_zip)/(1024**3):.2f} GB)')
        
        # Check top-level directories
        top_dirs = set()
        for name in zf.namelist():
            if '/' in name:
                top_dirs.add(name.split('/')[0])
        
        print(f'  Top-level directories: {sorted(top_dirs)}')
        
        # Check if it contains TU-DAT
        tudat_in_archive = any('TU-DAT' in name or 'tudat' in name.lower() for name in zf.namelist())
        print(f'  Contains TU-DAT references: {tudat_in_archive}')
print()

# 6. Inspect da folder
da_folder = os.path.join(base, 'da')
if os.path.exists(da_folder):
    print('DA FOLDER CONTENTS:')
    print('-'*80)
    for root, dirs, files in os.walk(da_folder):
        level = root.replace(da_folder, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:10]:  # Limit to first 10 per folder
            print(f'{subindent}{file}')
        if len(files) > 10:
            print(f'{subindent}... and {len(files) - 10} more files')
print()

# 7. Inspect TSBOW folder
tsbow_folder = os.path.join(base, 'TSBOW')
if os.path.exists(tsbow_folder):
    print('TSBOW FOLDER CONTENTS:')
    print('-'*80)
    for root, dirs, files in os.walk(tsbow_folder):
        level = root.replace(tsbow_folder, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:10]:
            print(f'{subindent}{file}')
        if len(files) > 10:
            print(f'{subindent}... and {len(files) - 10} more files')
print()
