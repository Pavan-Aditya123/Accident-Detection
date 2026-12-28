import zipfile
import os
import csv
import json
import random
from io import StringIO
from collections import defaultdict, Counter

ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'
SPLITS_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\dataset_splits'
PILOT_SEED = 42
FINAL_SEED = 456  # New seed for final split

# Target counts
TARGET_TRAIN = 1548  # Including 80 pilot train
TARGET_VAL = 332     # Including 20 pilot val
TARGET_TEST = 331    # Already reserved

print('='*80)
print('FINAL TRAIN/VAL/TEST SPLIT CREATION')
print('='*80)
print()

print(f'Target splits:')
print(f'  Train: {TARGET_TRAIN} (including 80 pilot train)')
print(f'  Val: {TARGET_VAL} (including 20 pilot val)')
print(f'  Test: {TARGET_TEST} (already reserved)')
print()

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    
    # Read metadata-synthetic.csv
    print('Reading metadata-synthetic.csv...')
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    print(f'Total synthetic videos: {len(synth_rows)}')
    print()
    
    # TASK 1: Recover pilot train/val videos
    print('TASK 1: RECOVERING PILOT TRAIN/VAL VIDEOS')
    print('-'*80)
    
    # Replicate pilot selection
    random.seed(PILOT_SEED)
    random.shuffle(synth_rows)
    pilot_videos = synth_rows[:100]
    
    # Split into train (80) and val (20) as per pilot dataset
    pilot_train = pilot_videos[:80]
    pilot_val = pilot_videos[80:100]
    
    pilot_train_names = set(v.get('rgb_path').split('/')[-1] for v in pilot_train)
    pilot_val_names = set(v.get('rgb_path').split('/')[-1] for v in pilot_val)
    
    print(f'Pilot train videos: {len(pilot_train_names)}')
    print(f'Pilot val videos: {len(pilot_val_names)}')
    print()
    
    # TASK 2: Read existing test set
    print('TASK 2: READING EXISTING TEST SET')
    print('-'*80)
    
    test_csv_path = os.path.join(SPLITS_DIR, 'synthetic_test_videos.csv')
    test_videos = []
    
    with open(test_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        test_videos = list(reader)
    
    test_video_names = set(v['rgb_path'].split('/')[-1] for v in test_videos)
    
    print(f'Existing test videos: {len(test_videos)}')
    print()
    
    # TASK 3: Calculate remaining pool
    print('TASK 3: CALCULATING REMAINING POOL')
    print('-'*80)
    
    excluded_names = pilot_train_names | pilot_val_names | test_video_names
    remaining_videos = [v for v in synth_rows if v.get('rgb_path').split('/')[-1] not in excluded_names]
    
    print(f'Excluded videos (pilot train + pilot val + test): {len(excluded_names)}')
    print(f'Remaining videos: {len(remaining_videos)}')
    print()
    
    # Calculate additional needed
    additional_train_needed = TARGET_TRAIN - len(pilot_train_names)
    additional_val_needed = TARGET_VAL - len(pilot_val_names)
    
    print(f'Additional train needed: {additional_train_needed}')
    print(f'Additional val needed: {additional_val_needed}')
    print(f'Total additional needed: {additional_train_needed + additional_val_needed}')
    print()
    
    # Verify we have enough
    if len(remaining_videos) < additional_train_needed + additional_val_needed:
        print(f'ERROR: Not enough remaining videos!')
        print(f'  Available: {len(remaining_videos)}')
        print(f'  Needed: {additional_train_needed + additional_val_needed}')
    else:
        print(f'Sufficient remaining videos: {len(remaining_videos)}')
    print()
    
    # TASK 4: Select additional train/val videos
    print('TASK 4: SELECTING ADDITIONAL TRAIN/VAL VIDEOS')
    print('-'*80)
    
    random.seed(FINAL_SEED)
    random.shuffle(remaining_videos)
    
    additional_train = remaining_videos[:additional_train_needed]
    additional_val = remaining_videos[additional_train_needed:additional_train_needed + additional_val_needed]
    
    print(f'Additional train selected: {len(additional_train)}')
    print(f'Additional val selected: {len(additional_val)}')
    print()
    
    # Combine with pilot
    final_train = pilot_train + additional_train
    final_val = pilot_val + additional_val
    final_test = test_videos
    
    print(f'Final train: {len(final_train)}')
    print(f'Final val: {len(final_val)}')
    print(f'Final test: {len(final_test)}')
    print()
    
    # TASK 5: Verify zero overlap
    print('TASK 5: VERIFYING ZERO OVERLAP')
    print('-'*80)
    
    final_train_names = set(v.get('rgb_path').split('/')[-1] for v in final_train)
    final_val_names = set(v.get('rgb_path').split('/')[-1] for v in final_val)
    final_test_names = set(v['rgb_path'].split('/')[-1] for v in final_test)
    
    train_val_overlap = final_train_names & final_val_names
    train_test_overlap = final_train_names & final_test_names
    val_test_overlap = final_val_names & final_test_names
    
    print(f'Train-Val overlap: {len(train_val_overlap)}')
    print(f'Train-Test overlap: {len(train_test_overlap)}')
    print(f'Val-Test overlap: {len(val_test_overlap)}')
    
    if len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0:
        print('STATUS: NO OVERLAP - VERIFIED')
    else:
        print('ERROR: OVERLAP DETECTED')
    print()
    
    # TASK 6: Save CSV files
    print('TASK 6: SAVING CSV FILES')
    print('-'*80)
    
    # Save train
    train_csv_path = os.path.join(SPLITS_DIR, 'train_videos.csv')
    with open(train_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rgb_path', 'annotations_path', 'type', 'weather', 'no_frames', 
                        'width', 'height', 'accident_frame', 'annotations_start_offset', 'split'])
        for video in final_train:
            writer.writerow([
                video.get('rgb_path'),
                video.get('annotations_path'),
                video.get('type'),
                video.get('weather'),
                video.get('no_frames'),
                video.get('width'),
                video.get('height'),
                video.get('accident_frame'),
                video.get('annotations_start_offset'),
                'train'
            ])
    print(f'Saved: {train_csv_path}')
    
    # Save val
    val_csv_path = os.path.join(SPLITS_DIR, 'val_videos.csv')
    with open(val_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rgb_path', 'annotations_path', 'type', 'weather', 'no_frames', 
                        'width', 'height', 'accident_frame', 'annotations_start_offset', 'split'])
        for video in final_val:
            writer.writerow([
                video.get('rgb_path'),
                video.get('annotations_path'),
                video.get('type'),
                video.get('weather'),
                video.get('no_frames'),
                video.get('width'),
                video.get('height'),
                video.get('accident_frame'),
                video.get('annotations_start_offset'),
                'val'
            ])
    print(f'Saved: {val_csv_path}')
    
    # Test CSV already exists, leave unchanged
    print(f'Test CSV: {test_csv_path} (unchanged)')
    print()
    
    # TASK 7: Generate distribution statistics
    print('TASK 7: DISTRIBUTION STATISTICS')
    print('-'*80)
    
    train_types = Counter(v.get('type') for v in final_train)
    train_weather = Counter(v.get('weather') for v in final_train)
    
    val_types = Counter(v.get('type') for v in final_val)
    val_weather = Counter(v.get('weather') for v in final_val)
    
    print('Train distribution by accident type:')
    for acc_type, count in sorted(train_types.items()):
        print(f'  {acc_type}: {count} ({count/len(final_train)*100:.1f}%)')
    
    print('Train distribution by weather:')
    for weather, count in sorted(train_weather.items()):
        print(f'  {weather}: {count} ({count/len(final_train)*100:.1f}%)')
    
    print('Val distribution by accident type:')
    for acc_type, count in sorted(val_types.items()):
        print(f'  {acc_type}: {count} ({count/len(final_val)*100:.1f}%)')
    
    print('Val distribution by weather:')
    for weather, count in sorted(val_weather.items()):
        print(f'  {weather}: {count} ({count/len(final_val)*100:.1f}%)')
    print()
    
    # Save metadata
    metadata = {
        'pilot_seed': PILOT_SEED,
        'final_seed': FINAL_SEED,
        'target_train': TARGET_TRAIN,
        'target_val': TARGET_VAL,
        'target_test': TARGET_TEST,
        'actual_train': len(final_train),
        'actual_val': len(final_val),
        'actual_test': len(final_test),
        'pilot_train_count': len(pilot_train_names),
        'pilot_val_count': len(pilot_val_names),
        'additional_train_count': len(additional_train),
        'additional_val_count': len(additional_val),
        'total_synthetic': len(synth_rows),
        'train_val_overlap': len(train_val_overlap),
        'train_test_overlap': len(train_test_overlap),
        'val_test_overlap': len(val_test_overlap),
        'train_distribution': dict(train_types),
        'val_distribution': dict(val_types),
        'train_weather_distribution': dict(train_weather),
        'val_weather_distribution': dict(val_weather)
    }
    
    metadata_path = os.path.join(SPLITS_DIR, 'final_split_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f'Saved metadata: {metadata_path}')

print()
print('='*80)
print('FINAL SPLIT CREATION COMPLETE')
print('='*80)
