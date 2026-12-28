import zipfile
import os
from io import StringIO
import csv

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT DATASET INSPECTION REPORT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # Basic info
    print('ZIP FILE INFO:')
    print(f'  Filename: archive.zip')
    print(f'  Size: {os.path.getsize(zip_path):,} bytes ({os.path.getsize(zip_path)/(1024**3):.2f} GB)')
    print(f'  Total files: {len(zf.namelist()):,}')
    print(f'  Uncompressed size: {sum(info.file_size for info in zf.filelist):,} bytes ({sum(info.file_size for info in zf.filelist)/(1024**3):.2f} GB)')
    print()
    
    # Categorize files
    real_videos = [n for n in zf.namelist() if n.startswith('real_videos/') and n.endswith('.mp4')]
    synthetic_videos = [n for n in zf.namelist() if n.startswith('synthetic_videos/') and n.endswith('.mp4')]
    annotation_files = [n for n in zf.namelist() if n.endswith(('.yaml', '.json', '.xml', '.txt')) and not n.startswith(('real_videos/', 'synthetic_videos/'))]
    metadata_files = [n for n in zf.namelist() if n.endswith('.csv')]
    doc_files = [n for n in zf.namelist() if any(x in n.lower() for x in ['readme', 'license', 'doc'])]
    
    print('FILE COUNTS:')
    print(f'  Real CCTV videos:     {len(real_videos):,}')
    print(f'  Synthetic CARLA:     {len(synthetic_videos):,}')
    print(f'  Annotation files:    {len(annotation_files):,}')
    print(f'  Metadata files:       {len(metadata_files):,}')
    print(f'  Documentation:        {len(doc_files):,}')
    print()
    
    # Directory structure
    print('DIRECTORY STRUCTURE:')
    dirs = set()
    for name in zf.namelist():
        parts = name.split('/')
        for i in range(len(parts)):
            if parts[i]:
                dirs.add('/'.join(parts[:i+1]))
    for d in sorted(dirs):
        print(f'  {d}/')
    print()
    
    # Metadata files
    print('METADATA FILES:')
    for f in metadata_files:
        print(f'  {f}')
    print()
    
    # Read annotation_classes.yaml
    print('ANNOTATION CLASSES:')
    print('-'*80)
    try:
        with zf.open('annotation_classes.yaml') as f:
            print(f.read().decode('utf-8'))
    except Exception as e:
        print(f'Error: {e}')
    print()
    
    # Read metadata-real.csv columns and sample
    print('METADATA-REAL.CSV STRUCTURE:')
    print('-'*80)
    try:
        with zf.open('metadata-real.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')
            print('Columns:', lines[0])
            print(f'Total rows: {len(lines)}')
            print()
            print('Sample rows (first 5):')
            for line in lines[:5]:
                print(f'  {line}')
    except Exception as e:
        print(f'Error: {e}')
    print()
    
    # Read metadata-synthetic.csv columns and sample
    print('METADATA-SYNTHETIC.CSV STRUCTURE:')
    print('-'*80)
    try:
        with zf.open('metadata-synthetic.csv') as f:
            content = f.read().decode('utf-8')
            lines = content.split('\n')
            print('Columns:', lines[0])
            print(f'Total rows: {len(lines)}')
            print()
            print('Sample rows (first 5):')
            for line in lines[:5]:
                print(f'  {line}')
    except Exception as e:
        print(f'Error: {e}')
    print()
    
    # Documentation files
    print('DOCUMENTATION FILES:')
    for f in doc_files:
        info = zf.getinfo(f)
        print(f'  {info.file_size:,} bytes  {f}')
        if f.lower().endswith(('.txt', '.md')):
            try:
                with zf.open(f) as file:
                    content = file.read().decode('utf-8')[:500]
                    print(f'  Content preview: {content[:200]}...')
            except:
                pass
    print()
    
    # Video size stats
    print('REAL VIDEO SIZE STATS:')
    if real_videos:
        sizes = [zf.getinfo(v).file_size for v in real_videos]
        print(f'  Total: {sum(sizes):,} bytes ({sum(sizes)/(1024**3):.2f} GB)')
        print(f'  Avg: {sum(sizes)/len(sizes):,.0f} bytes')
        print(f'  Min: {min(sizes):,} bytes')
        print(f'  Max: {max(sizes):,} bytes')
    print()
    
    print('SYNTHETIC VIDEO SIZE STATS:')
    if synthetic_videos:
        sizes = [zf.getinfo(v).file_size for v in synthetic_videos]
        print(f'  Total: {sum(sizes):,} bytes ({sum(sizes)/(1024**3):.2f} GB)')
        print(f'  Avg: {sum(sizes)/len(sizes):,.0f} bytes')
        print(f'  Min: {min(sizes):,} bytes')
        print(f'  Max: {max(sizes):,} bytes')
    print()
    
    # Check for duplicates
    print('DUPLICATE CHECK:')
    all_files = [n.split('/')[-1] for n in zf.namelist() if not n.endswith('/')]
    duplicates = [f for f in set(all_files) if all_files.count(f) > 1]
    if duplicates:
        print(f'  Found {len(duplicates)} duplicate filenames')
    else:
        print('  No duplicate filenames found')
    print()
    
    # CRC check
    print('CORRUPTION CHECK:')
    bad = zf.testzip()
    if bad:
        print(f'  Corrupted files: {bad}')
    else:
        print('  No corruption detected')
