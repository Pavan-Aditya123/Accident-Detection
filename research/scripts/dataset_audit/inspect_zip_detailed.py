import zipfile
import os
import csv
from io import StringIO

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('DETAILED ZIP FILE INSPECTION')
print('=' * 80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # Count files by type and directory
    real_videos = []
    synthetic_videos = []
    annotation_files = []
    metadata_files = []
    other_files = []
    
    for name in zf.namelist():
        if name.endswith('/'):
            continue
        if name.startswith('real_videos/') and name.endswith('.mp4'):
            real_videos.append(name)
        elif name.startswith('synthetic_videos/') and name.endswith('.mp4'):
            synthetic_videos.append(name)
        elif name.endswith('.yaml') or name.endswith('.json') or name.endswith('.xml') or name.endswith('.txt'):
            annotation_files.append(name)
        elif name.endswith('.csv'):
            metadata_files.append(name)
        else:
            other_files.append(name)
    
    print('FILE COUNTS BY CATEGORY:')
    print('-' * 80)
    print(f'  Real CCTV videos (MP4):     {len(real_videos):,}')
    print(f'  Synthetic CARLA videos:    {len(synthetic_videos):,}')
    print(f'  Annotation files:          {len(annotation_files):,}')
    print(f'  Metadata files (CSV):      {len(metadata_files):,}')
    print(f'  Other files:               {len(other_files):,}')
    print(f'  Total files:               {len(zf.namelist()):,}')
    print()
    
    print('DIRECTORY STRUCTURE:')
    print('-' * 80)
    dirs = set()
    for name in zf.namelist():
        parts = name.split('/')
        for i in range(len(parts)):
            if parts[i]:
                dirs.add('/'.join(parts[:i+1]))
    for d in sorted(dirs):
        print(f'  {d}/')
    print()
    
    print('ANNOTATION AND METADATA FILES:')
    print('-' * 80)
    for f in sorted(annotation_files + metadata_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:>10,} bytes  {f}')
    print()
    
    print('OTHER FILES (likely documentation):')
    print('-' * 80)
    for f in sorted(other_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:>10,} bytes  {f}')
    print()
    
    # Read annotation_classes.yaml
    print('ANNOTATION CLASSES YAML CONTENT:')
    print('-' * 80)
    try:
        with zf.open('annotation_classes.yaml') as f:
            content = f.read().decode('utf-8')
            print(content)
    except Exception as e:
        print(f'  Error reading: {e}')
    print()
    
    # Read metadata-real.csv (first 20 lines)
    print('METADATA-REAL.CSV (first 20 lines):')
    print('-' * 80)
    try:
        with zf.open('metadata-real.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')[:20]
            for line in lines:
                print(f'  {line}')
    except Exception as e:
        print(f'  Error reading: {e}')
    print()
    
    # Read metadata-synthetic.csv (first 20 lines)
    print('METADATA-SYNTHETIC.CSV (first 20 lines):')
    print('-' * 80)
    try:
        with zf.open('metadata-synthetic.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')[:20]
            for line in lines:
                print(f'  {line}')
    except Exception as e:
        print(f'  Error reading: {e}')
    print()
    
    # Check for README or license files
    print('POTENTIAL DOCUMENTATION FILES:')
    print('-' * 80)
    doc_files = [f for f in zf.namelist() if any(x in f.lower() for x in ['readme', 'license', 'doc', 'txt', 'md'])]
    for f in sorted(doc_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:>10,} bytes  {f}')
    print()
    
    # Video size statistics
    print('REAL VIDEO SIZE STATISTICS:')
    print('-' * 80)
    sizes = [zf.getinfo(v).file_size for v in real_videos]
    if sizes:
        print(f'  Total size:     {sum(sizes):,} bytes ({sum(sizes)/(1024**3):.2f} GB)')
        print(f'  Average size:   {sum(sizes)/len(sizes):,.0f} bytes')
        print(f'  Min size:       {min(sizes):,} bytes')
        print(f'  Max size:       {max(sizes):,} bytes')
    print()
    
    print('SYNTHETIC VIDEO SIZE STATISTICS:')
    print('-' * 80)
    sizes = [zf.getinfo(v).file_size for v in synthetic_videos]
    if sizes:
        print(f'  Total size:     {sum(sizes):,} bytes ({sum(sizes)/(1024**3):.2f} GB)')
        print(f'  Average size:   {sum(sizes)/len(sizes):,.0f} bytes')
        print(f'  Min size:       {min(sizes):,} bytes')
        print(f'  Max size:       {max(sizes):,} bytes')
    print()
    
    # Check for potential corruption (CRC errors)
    print('CORRUPTION CHECK (CRC validation):')
    print('-' * 80)
    bad_files = []
    for info in zf.filelist:
        try:
            zf.testzip()
        except:
            bad_files.append(info.filename)
    
    if bad_files:
        print(f'  Found {len(bad_files)} potentially corrupted files:')
        for f in bad_files[:10]:
            print(f'    {f}')
        if len(bad_files) > 10:
            print(f'    ... and {len(bad_files)-10} more')
    else:
        print('  No CRC errors detected in ZIP file')
    print()
