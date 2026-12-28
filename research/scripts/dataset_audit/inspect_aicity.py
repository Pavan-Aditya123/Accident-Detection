import zipfile
import os
import json
from io import StringIO

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\AICity21-Track4-Anomaly-Detection.zip'

print('='*80)
print('AI CITY CHALLENGE 2021 TRACK 4 DATASET INSPECTION')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # Basic info
    print('ZIP FILE INFO:')
    print(f'  Filename: AICity21-Track4-Anomaly-Detection.zip')
    print(f'  Size: {os.path.getsize(zip_path):,} bytes ({os.path.getsize(zip_path)/(1024**3):.2f} GB)')
    print(f'  Total files: {len(zf.namelist()):,}')
    print(f'  Uncompressed size: {sum(info.file_size for info in zf.filelist):,} bytes ({sum(info.file_size for info in zf.filelist)/(1024**3):.2f} GB)')
    print()
    
    # Directory structure
    print('DIRECTORY STRUCTURE:')
    print('-'*80)
    dirs = set()
    for name in zf.namelist():
        parts = name.split('/')
        for i in range(len(parts)):
            if parts[i]:
                dirs.add('/'.join(parts[:i+1]))
    for d in sorted(dirs):
        print(f'  {d}/')
    print()
    
    # Categorize files
    train_videos = [n for n in zf.namelist() if 'train' in n.lower() and n.endswith('.mp4')]
    test_videos = [n for n in zf.namelist() if 'test' in n.lower() and n.endswith('.mp4')]
    all_videos = [n for n in zf.namelist() if n.endswith('.mp4')]
    annotation_files = [n for n in zf.namelist() if n.endswith(('.txt', '.json', '.csv', '.xml')) and not n.endswith('.mp4')]
    doc_files = [n for n in zf.namelist() if any(x in n.lower() for x in ['readme', 'license', 'doc', 'txt']) and not n.endswith('.mp4')]
    
    print('FILE COUNTS:')
    print(f'  Training videos:     {len(train_videos):,}')
    print(f'  Testing videos:      {len(test_videos):,}')
    print(f'  Total videos:        {len(all_videos):,}')
    print(f'  Annotation files:    {len(annotation_files):,}')
    print(f'  Documentation:       {len(doc_files):,}')
    print()
    
    # Video size stats
    print('VIDEO SIZE STATISTICS:')
    print('-'*80)
    if all_videos:
        sizes = [zf.getinfo(v).file_size for v in all_videos]
        print(f'  Total: {sum(sizes):,} bytes ({sum(sizes)/(1024**3):.2f} GB)')
        print(f'  Avg: {sum(sizes)/len(sizes):,.0f} bytes')
        print(f'  Min: {min(sizes):,} bytes')
        print(f'  Max: {max(sizes):,} bytes')
    print()
    
    # Annotation files
    print('ANNOTATION FILES:')
    print('-'*80)
    for f in sorted(annotation_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:,} bytes  {f}')
    print()
    
    # Documentation files
    print('DOCUMENTATION FILES:')
    print('-'*80)
    for f in sorted(doc_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:,} bytes  {f}')
        if f.lower().endswith(('.txt', '.md')):
            try:
                with zf.open(f) as file:
                    content = file.read().decode('utf-8', errors='ignore')[:1000]
                    print(f'  Content preview:')
                    for line in content.split('\n')[:10]:
                        print(f'    {line}')
            except Exception as e:
                print(f'  Error reading: {e}')
    print()
    
    # Read annotation files (TXT/JSON)
    print('ANNOTATION FILE CONTENTS:')
    print('-'*80)
    for f in sorted(annotation_files)[:5]:  # First 5 annotation files
        print(f'\nFile: {f}')
        try:
            with zf.open(f) as file:
                if f.endswith('.json'):
                    content = file.read().decode('utf-8')
                    data = json.loads(content)
                    print(f'  JSON keys: {list(data.keys()) if isinstance(data, dict) else type(data)}')
                    print(f'  Preview: {str(data)[:500]}')
                else:
                    content = file.read().decode('utf-8', errors='ignore')
                    lines = content.split('\n')[:10]
                    print(f'  First 10 lines:')
                    for line in lines:
                        print(f'    {line}')
        except Exception as e:
            print(f'  Error: {e}')
    print()
    
    # CRC check
    print('CORRUPTION CHECK:')
    bad = zf.testzip()
    if bad:
        print(f'  Corrupted files: {bad}')
    else:
        print('  No corruption detected')
