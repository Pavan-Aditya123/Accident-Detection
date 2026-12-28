import zipfile
import os
import io
import re

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\AICity21-Track4-Anomaly-Detection.zip'

print('='*80)
print('AI CITY CHALLENGE 2021 TRACK 4 - DETAILED INSPECTION')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    # Read ReadMe.txt first
    print('README.TXT CONTENT:')
    print('-'*80)
    try:
        with zf.open('AIC21-Track4-Anomaly-Detection/ReadMe.txt') as f:
            readme = f.read().decode('utf-8', errors='ignore')
            print(readme)
    except Exception as e:
        print(f'Error: {e}')
    print()
    
    # Read train-anomaly-results.txt
    print('TRAIN-ANOMALY-RESULTS.TXT CONTENT:')
    print('-'*80)
    try:
        with zf.open('AIC21-Track4-Anomaly-Detection/train-anomaly-results.txt') as f:
            results = f.read().decode('utf-8', errors='ignore')
            print(results)
            print()
            
            # Parse the file
            lines = results.strip().split('\n')
            print(f'Total lines: {len(lines)}')
            print()
            
            # Count distinct videos
            video_ids = set()
            for line in lines:
                parts = line.split()
                if len(parts) >= 1:
                    video_ids.add(parts[0])
            
            print(f'Distinct training videos with annotations: {len(video_ids)}')
            print(f'Total anomaly intervals: {len(lines)}')
            print()
            
            # Show sample
            print('Sample lines:')
            for line in lines[:10]:
                print(f'  {line}')
    except Exception as e:
        print(f'Error: {e}')
    print()
    
    # Count test videos
    print('TEST VIDEOS:')
    print('-'*80)
    test_videos = [n for n in zf.namelist() if 'aic21-track4-test-data' in n and n.endswith('.mp4')]
    print(f'Total test videos: {len(test_videos)}')
    print(f'Test video IDs: {sorted([int(n.split("/")[-1].replace(".mp4", "")) for n in test_videos])[:20]}...')
    print()
    
    # Check for test annotations
    print('TEST ANNOTATION FILES:')
    print('-'*80)
    test_annotations = [n for n in zf.namelist() if 'test' in n.lower() and n.endswith(('.txt', '.json', '.csv'))]
    if test_annotations:
        for f in test_annotations:
            print(f'  {f}')
    else:
        print('  No test annotation files found in archive')
    print()
    
    # Count training videos
    print('TRAINING VIDEOS:')
    print('-'*80)
    train_videos = [n for n in zf.namelist() if 'train' in n.lower() and n.endswith('.mp4')]
    print(f'Total training videos found: {len(train_videos)}')
    if train_videos:
        for v in train_videos[:10]:
            print(f'  {v}')
    print()
    
    # List all files for structure
    print('ALL FILES IN ARCHIVE:')
    print('-'*80)
    for name in sorted(zf.namelist())[:50]:
        info = zf.getinfo(name)
        print(f'  {info.file_size:>12,} bytes  {name}')
    if len(zf.namelist()) > 50:
        print(f'  ... and {len(zf.namelist()) - 50} more files')
