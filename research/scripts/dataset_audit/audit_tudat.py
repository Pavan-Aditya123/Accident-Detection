import zipfile
import os
from collections import defaultdict

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\TU-DAT-20261226T121938Z-1-001.zip'

print('='*80)
print('TU-DAT DATASET AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # Basic info
    print('ZIP FILE INFO:')
    print(f'  Filename: TU-DAT-20261226T121938Z-1-001.zip')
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
    
    # Count files by folder
    print('FILE COUNTS BY FOLDER:')
    print('-'*80)
    folder_counts = defaultdict(int)
    folder_video_counts = defaultdict(int)
    folder_mp4 = defaultdict(int)
    folder_mov = defaultdict(int)
    
    for name in zf.namelist():
        if name.endswith('/'):
            continue
        folder = '/'.join(name.split('/')[:-1])
        folder_counts[folder] += 1
        if name.endswith('.mp4'):
            folder_video_counts[folder] += 1
            folder_mp4[folder] += 1
        elif name.endswith('.mov'):
            folder_video_counts[folder] += 1
            folder_mov[folder] += 1
    
    for folder in sorted(folder_counts.keys()):
        print(f'  {folder}/')
        print(f'    Total files: {folder_counts[folder]}')
        print(f'    Videos: {folder_video_counts[folder]} (MP4: {folder_mp4[folder]}, MOV: {folder_mov[folder]})')
    print()
    
    # Total counts
    print('TOTAL COUNTS:')
    print('-'*80)
    total_mp4 = sum(folder_mp4.values())
    total_mov = sum(folder_mov.values())
    total_videos = total_mp4 + total_mov
    print(f'  Total MP4 videos: {total_mp4}')
    print(f'  Total MOV videos: {total_mov}')
    print(f'  Total videos: {total_videos}')
    print()
    
    # Search for annotation files
    print('ANNOTATION FILES:')
    print('-'*80)
    annotation_extensions = ['.xml', '.json', '.txt', '.csv', '.yaml', '.yml']
    annotation_files = []
    for name in zf.namelist():
        if any(name.lower().endswith(ext) for ext in annotation_extensions):
            annotation_files.append(name)
    
    if annotation_files:
        for f in sorted(annotation_files):
            info = zf.getinfo(f)
            print(f'  {info.file_size:,} bytes  {f}')
    else:
        print('  No annotation files found')
    print()
    
    # Check for documentation
    print('DOCUMENTATION FILES:')
    print('-'*80)
    doc_keywords = ['readme', 'license', 'doc', 'txt', 'md', 'pdf']
    doc_files = []
    for name in zf.namelist():
        if any(kw in name.lower() for kw in doc_keywords):
            if not name.endswith(('.mp4', '.mov')):
                doc_files.append(name)
    
    if doc_files:
        for f in sorted(doc_files):
            info = zf.getinfo(f)
            print(f'  {info.file_size:,} bytes  {f}')
            # Try to read text files
            if f.lower().endswith(('.txt', '.md')):
                try:
                    with zf.open(f) as file:
                        content = file.read().decode('utf-8', errors='ignore')[:2000]
                        print(f'  Content preview:')
                        for line in content.split('\n')[:15]:
                            print(f'    {line}')
                except Exception as e:
                    print(f'  Error reading: {e}')
    else:
        print('  No documentation files found')
    print()
    
    # Hidden/system files
    print('HIDDEN/SYSTEM FILES:')
    print('-'*80)
    hidden_files = [n for n in zf.namelist() if n.startswith('.') or '.DS_Store' in n or 'Thumbs' in n]
    if hidden_files:
        for f in hidden_files:
            print(f'  {f}')
    else:
        print('  None found')
    print()
    
    # Sample videos from each category
    print('SAMPLE VIDEOS FROM EACH CATEGORY:')
    print('-'*80)
    categories = {
        'Positive_Vidoes': [n for n in zf.namelist() if 'Positive_Vidoes' in n and n.endswith('.mp4')],
        'Negative_Videos': [n for n in zf.namelist() if 'Negative_Videos' in n and n.endswith('.mp4')],
        'challenging-environment': [n for n in zf.namelist() if 'challenging-environment' in n and n.endswith('.mp4')],
        'Rash-Driving': [n for n in zf.namelist() if 'Rash-Driving' in n and n.endswith('.mp4')]
    }
    
    for cat, videos in categories.items():
        if videos:
            print(f'\n  {cat}: {len(videos)} videos')
            print(f'  Sample files:')
            for v in videos[:5]:
                info = zf.getinfo(v)
                print(f'    {info.file_size:,} bytes  {v.split("/")[-1]}')
    print()
    
    # CRC check
    print('CORRUPTION CHECK:')
    bad = zf.testzip()
    if bad:
        print(f'  Corrupted files: {bad}')
    else:
        print('  No corruption detected')
