import zipfile
import os
import csv
import json
import random
from io import StringIO
from collections import defaultdict, Counter

ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'
PILOT_OUTPUT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\pilot_yolo_dataset'
SPLITS_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\dataset_splits'
PILOT_SEED = 42
TEST_SEED = 123  # Different seed for test set
NUM_TEST_VIDEOS = 331

print('='*80)
print('SYNTHETIC TEST SET RESERVATION')
print('='*80)
print()

# Create splits directory
os.makedirs(SPLITS_DIR, exist_ok=True)

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    
    # Read metadata-synthetic.csv
    print('Reading metadata-synthetic.csv...')
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    print(f'Total synthetic videos: {len(synth_rows)}')
    print()
    
    # TASK 1: Identify pilot dataset videos using the same selection logic
    print('TASK 1: IDENTIFYING PILOT DATASET VIDEOS')
    print('-'*80)
    
    random.seed(PILOT_SEED)
    random.shuffle(synth_rows)
    pilot_videos = synth_rows[:100]
    
    pilot_video_names = set(v.get('rgb_path').split('/')[-1] for v in pilot_videos)
    
    print(f'Pilot dataset videos: {len(pilot_video_names)}')
    print(f'Pilot seed: {PILOT_SEED}')
    print()
    
    # Count pilot distribution
    pilot_types = Counter(v.get('type') for v in pilot_videos)
    pilot_weather = Counter(v.get('weather') for v in pilot_videos)
    
    print('Pilot distribution by accident type:')
    for acc_type, count in pilot_types.items():
        print(f'  {acc_type}: {count}')
    
    print('Pilot distribution by weather:')
    for weather, count in pilot_weather.items():
        print(f'  {weather}: {count}')
    print()
    
    # TASK 2: Select test videos from remaining pool
    print('TASK 2: SELECTING TEST VIDEOS FROM REMAINING POOL')
    print('-'*80)
    
    # Exclude pilot videos
    remaining_videos = [v for v in synth_rows if v.get('rgb_path').split('/')[-1] not in pilot_video_names]
    
    print(f'Remaining videos after excluding pilot: {len(remaining_videos)}')
    print()
    
    # Select test videos with diversity
    random.seed(TEST_SEED)
    random.shuffle(remaining_videos)
    test_videos = remaining_videos[:NUM_TEST_VIDEOS]
    
    print(f'Test videos selected: {len(test_videos)}')
    print(f'Test seed: {TEST_SEED}')
    print()
    
    # Count test distribution
    test_types = Counter(v.get('type') for v in test_videos)
    test_weather = Counter(v.get('weather') for v in test_videos)
    
    print('Test distribution by accident type:')
    for acc_type, count in test_types.items():
        print(f'  {acc_type}: {count}')
    
    print('Test distribution by weather:')
    for weather, count in test_weather.items():
        print(f'  {weather}: {count}')
    print()
    
    # TASK 3: Verify zero overlap
    print('TASK 3: VERIFYING ZERO OVERLAP')
    print('-'*80)
    
    test_video_names = set(v.get('rgb_path').split('/')[-1] for v in test_videos)
    overlap = pilot_video_names.intersection(test_video_names)
    
    print(f'Pilot videos: {len(pilot_video_names)}')
    print(f'Test videos: {len(test_video_names)}')
    print(f'Overlap: {len(overlap)}')
    
    if len(overlap) == 0:
        print('STATUS: NO OVERLAP - VERIFIED')
    else:
        print(f'ERROR: OVERLAP DETECTED: {overlap}')
    print()
    
    # TASK 4: Save test videos CSV
    print('TASK 4: SAVING TEST VIDEOS CSV')
    print('-'*80)
    
    csv_path = os.path.join(SPLITS_DIR, 'synthetic_test_videos.csv')
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rgb_path', 'annotations_path', 'type', 'weather', 'no_frames', 
                        'width', 'height', 'accident_frame', 'annotations_start_offset'])
        
        for video in test_videos:
            writer.writerow([
                video.get('rgb_path'),
                video.get('annotations_path'),
                video.get('type'),
                video.get('weather'),
                video.get('no_frames'),
                video.get('width'),
                video.get('height'),
                video.get('accident_frame'),
                video.get('annotations_start_offset')
            ])
    
    print(f'Saved: {csv_path}')
    print()
    
    # Save selection metadata
    metadata = {
        'test_seed': TEST_SEED,
        'pilot_seed': PILOT_SEED,
        'num_test_videos': NUM_TEST_VIDEOS,
        'num_pilot_videos': 100,
        'total_synthetic_videos': len(synth_rows),
        'remaining_after_pilot': len(remaining_videos),
        'selection_method': 'Random sampling with fixed seed after excluding pilot videos',
        'pilot_video_names': sorted(list(pilot_video_names)),
        'test_video_names': sorted(list(test_video_names)),
        'overlap_count': len(overlap),
        'overlap_videos': sorted(list(overlap)) if overlap else []
    }
    
    metadata_path = os.path.join(SPLITS_DIR, 'test_set_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f'Saved metadata: {metadata_path}')
    print()

print()
print('='*80)
print('TEST SET RESERVATION COMPLETE')
print('='*80)
