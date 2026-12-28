import zipfile
import os
import csv
import json
import yaml
import cv2
import numpy as np
import random
from io import StringIO
from collections import defaultdict, Counter
from pathlib import Path

# Configuration
ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'
PILOT_OUTPUT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\pilot_yolo_dataset'
NUM_VIDEOS = 100
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# Road-user classes to include (based on annotation_classes.yaml)
ROAD_USER_CLASSES = {
    2: 'Car',
    3: 'Truck',
    4: 'Bus',
    13: 'Rider',  # Motorcycle rider
    29: 'Van'
}

# Classes to exclude
EXCLUDED_CLASSES = {
    19: 'Bicycle',
    8: 'Pedestrian'
}

random.seed(RANDOM_SEED)

print('='*80)
print('PILOT YOLO DATASET CREATION')
print('='*80)
print()

print(f'Configuration:')
print(f'  Source: {ZIP_PATH}')
print(f'  Output: {PILOT_OUTPUT_DIR}')
print(f'  Videos to process: {NUM_VIDEOS}')
print(f'  Train/Val split: {TRAIN_RATIO}/{1-TRAIN_RATIO}')
print(f'  Random seed: {RANDOM_SEED}')
print()

# Create output directories
os.makedirs(PILOT_OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(PILOT_OUTPUT_DIR, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(PILOT_OUTPUT_DIR, 'images', 'val'), exist_ok=True)
os.makedirs(os.path.join(PILOT_OUTPUT_DIR, 'labels', 'train'), exist_ok=True)
os.makedirs(os.path.join(PILOT_OUTPUT_DIR, 'labels', 'val'), exist_ok=True)

# Open ZIP
with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    
    # Read metadata-synthetic.csv
    print('Reading metadata-synthetic.csv...')
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    print(f'Total synthetic videos: {len(synth_rows)}')
    
    # Read annotation_classes.yaml
    print('Reading annotation_classes.yaml...')
    with zf.open('annotation_classes.yaml') as f:
        classes_yaml = yaml.safe_load(f.read().decode('utf-8'))
    
    # Create class mapping
    original_to_yolo = {}
    yolo_to_original = {}
    yolo_to_name = {}
    
    yolo_id = 0
    for original_id, class_name in classes_yaml['names'].items():
        original_id = int(original_id)
        if original_id in ROAD_USER_CLASSES:
            original_to_yolo[original_id] = yolo_id
            yolo_to_original[yolo_id] = original_id
            yolo_to_name[yolo_id] = ROAD_USER_CLASSES[original_id]
            yolo_id += 1
    
    print(f'Included classes ({len(original_to_yolo)}):')
    for yid, name in yolo_to_name.items():
        print(f'  {yid}: {name}')
    
    print(f'Excluded classes ({len(EXCLUDED_CLASSES)}):')
    for orig_id, name in EXCLUDED_CLASSES.items():
        print(f'  {orig_id}: {name}')
    print()
    
    # Get JSON file mapping
    print('Building JSON file index...')
    all_json_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]
    json_by_basename = {}
    for json_path in actual_annotation_files:
        basename = json_path.split('/')[-1]
        json_by_basename[basename] = json_path
    
    print(f'JSON annotation files: {len(json_by_basename)}')
    print()
    
    # Select diverse videos
    print('Selecting diverse videos...')
    type_weather_groups = defaultdict(list)
    for row in synth_rows:
        key = (row.get('type', ''), row.get('weather', ''))
        type_weather_groups[key].append(row)
    
    selected_samples = []
    for (acc_type, weather), rows in type_weather_groups.items():
        if len(selected_samples) < NUM_VIDEOS:
            selected_samples.append(rows[0])
    
    # Shuffle for randomness
    random.shuffle(selected_samples)
    selected_samples = selected_samples[:NUM_VIDEOS]
    
    print(f'Selected {len(selected_samples)} videos')
    
    # Count by type and weather
    type_counts = Counter(s.get('type') for s in selected_samples)
    weather_counts = Counter(s.get('weather') for s in selected_samples)
    
    print('Distribution by accident type:')
    for acc_type, count in type_counts.items():
        print(f'  {acc_type}: {count}')
    
    print('Distribution by weather:')
    for weather, count in weather_counts.items():
        print(f'  {weather}: {count}')
    print()
    
    # Split into train/val at video level
    split_idx = int(len(selected_samples) * TRAIN_RATIO)
    train_videos = selected_samples[:split_idx]
    val_videos = selected_samples[split_idx:]
    
    print(f'Train videos: {len(train_videos)}')
    print(f'Val videos: {len(val_videos)}')
    print()
    
    # Statistics
    stats = {
        'total_videos': len(selected_samples),
        'train_videos': len(train_videos),
        'val_videos': len(val_videos),
        'total_frames': 0,
        'total_objects': 0,
        'rejected_boxes': 0,
        'excluded_objects': 0,
        'class_distribution': defaultdict(int),
        'excluded_class_distribution': defaultdict(int)
    }
    
    # Process videos
    print('Processing videos...')
    
    for split_name, video_list in [('train', train_videos), ('val', val_videos)]:
        print(f'\nProcessing {split_name} set ({len(video_list)} videos)...')
        
        for i, sample in enumerate(video_list):
            video_name = sample.get('rgb_path').split('/')[-1]
            video_path = sample.get('rgb_path')
            
            print(f'  [{i+1}/{len(video_list)}] {video_name}')
            
            # Get JSON
            expected_json_name = video_name.replace('.mp4', '.json')
            if expected_json_name not in json_by_basename:
                print(f'    WARNING: JSON not found, skipping')
                continue
            
            json_path = json_by_basename[expected_json_name]
            offset = int(sample.get('annotations_start_offset', 0))
            video_width = int(sample.get('width', 0))
            video_height = int(sample.get('height', 0))
            total_frames = int(sample.get('no_frames', 0))
            
            try:
                # Read JSON
                with zf.open(json_path) as f:
                    data = json.load(f)
                
                # Extract video to temp file
                temp_video_path = os.path.join(PILOT_OUTPUT_DIR, f'temp_{video_name}')
                with zf.open(video_path) as f:
                    with open(temp_video_path, 'wb') as temp_f:
                        temp_f.write(f.read())
                
                # Open video
                cap = cv2.VideoCapture(temp_video_path)
                if not cap.isOpened():
                    print(f'    WARNING: Could not open video, skipping')
                    os.remove(temp_video_path)
                    continue
                
                # Process frames (sample every 10th frame for pilot)
                frame_step = 10
                processed_frames = 0
                
                if 'base' in data:
                    for iter_data in data['base'][::frame_step]:  # Sample iterations
                        iter_num = iter_data.get('iteration', 0)
                        video_frame_idx = iter_num - offset
                        
                        if video_frame_idx < 0 or video_frame_idx >= total_frames:
                            continue
                        
                        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
                        ret, frame = cap.read()
                        
                        if not ret:
                            continue
                        
                        # Get objects at this iteration
                        objects = iter_data.get('objects', [])
                        
                        # Convert to YOLO format
                        yolo_labels = []
                        for obj in objects:
                            bbox = obj.get('2d_bbox', [])
                            tag = obj.get('tag', None)
                            
                            if tag is None:
                                continue
                            
                            # Check if class is included or excluded
                            if tag in EXCLUDED_CLASSES:
                                stats['excluded_objects'] += 1
                                stats['excluded_class_distribution'][EXCLUDED_CLASSES[tag]] += 1
                                continue
                            
                            if tag not in original_to_yolo:
                                continue  # Skip other classes not in our target set
                            
                            if len(bbox) == 2 and all(isinstance(p, list) for p in bbox):
                                x1, y1 = bbox[0]
                                x2, y2 = bbox[1]
                                
                                # Validate box
                                if x1 >= x2 or y1 >= y2:
                                    stats['rejected_boxes'] += 1
                                    continue
                                
                                if x1 < 0 or y1 < 0 or x2 > video_width or y2 > video_height:
                                    stats['rejected_boxes'] += 1
                                    continue
                                
                                # Convert to YOLO format
                                center_x = (x1 + x2) / 2 / video_width
                                center_y = (y1 + y2) / 2 / video_height
                                width = (x2 - x1) / video_width
                                height = (y2 - y1) / video_height
                                
                                yolo_class_id = original_to_yolo[tag]
                                yolo_labels.append(f'{yolo_class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}')
                                stats['class_distribution'][yolo_to_name[yolo_class_id]] += 1
                        
                        if yolo_labels:
                            # Save frame
                            frame_filename = f'{video_name}_frame{video_frame_idx:06d}.jpg'
                            image_path = os.path.join(PILOT_OUTPUT_DIR, 'images', split_name, frame_filename)
                            cv2.imwrite(image_path, frame)
                            
                            # Save label
                            label_filename = frame_filename.replace('.jpg', '.txt')
                            label_path = os.path.join(PILOT_OUTPUT_DIR, 'labels', split_name, label_filename)
                            with open(label_path, 'w') as lf:
                                lf.write('\n'.join(yolo_labels))
                            
                            stats['total_frames'] += 1
                            stats['total_objects'] += len(yolo_labels)
                            processed_frames += 1
                
                cap.release()
                os.remove(temp_video_path)
                print(f'    Processed {processed_frames} frames')
            
            except Exception as e:
                print(f'    ERROR: {e}')
                import traceback
                traceback.print_exc()

# Create data.yaml
print('\nCreating data.yaml...')
data_yaml = {
    'path': PILOT_OUTPUT_DIR,
    'train': 'images/train',
    'val': 'images/val',
    'names': yolo_to_name
}

with open(os.path.join(PILOT_OUTPUT_DIR, 'data.yaml'), 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

# Save class mapping
class_mapping = {
    'original_to_yolo': original_to_yolo,
    'yolo_to_original': yolo_to_original,
    'yolo_to_name': yolo_to_name,
    'excluded_classes': EXCLUDED_CLASSES
}

with open(os.path.join(PILOT_OUTPUT_DIR, 'class_mapping.json'), 'w') as f:
    json.dump(class_mapping, f, indent=2)

# Generate audit report
print('\nGenerating audit report...')
report_lines = [
    '='*80,
    'PILOT YOLO DATASET AUDIT REPORT',
    '='*80,
    '',
    'CONFIGURATION:',
    f'  Source archive: {ZIP_PATH}',
    f'  Output directory: {PILOT_OUTPUT_DIR}',
    f'  Videos selected: {NUM_VIDEOS}',
    f'  Train/Val split: {TRAIN_RATIO}/{1-TRAIN_RATIO}',
    f'  Random seed: {RANDOM_SEED}',
    '',
    'DATASET STATISTICS:',
    f'  Total videos: {stats["total_videos"]}',
    f'  Train videos: {stats["train_videos"]}',
    f'  Val videos: {stats["val_videos"]}',
    f'  Total frames extracted: {stats["total_frames"]}',
    f'  Total object annotations: {stats["total_objects"]}',
    f'  Rejected bounding boxes: {stats["rejected_boxes"]}',
    f'  Excluded objects (pedestrian/bicycle): {stats["excluded_objects"]}',
    '',
    'CLASS DISTRIBUTION (included):'
]

for class_name, count in sorted(stats['class_distribution'].items()):
    report_lines.append(f'  {class_name}: {count}')

report_lines.extend([
    '',
    'EXCLUDED CLASS DISTRIBUTION:'
])

for class_name, count in sorted(stats['excluded_class_distribution'].items()):
    report_lines.append(f'  {class_name}: {count}')

report_lines.extend([
    '',
    'CLASS MAPPING:',
    f'  Original tag -> YOLO ID: {original_to_yolo}',
    f'  YOLO ID -> Class name: {yolo_to_name}',
    '',
    'FRAME MAPPING:',
    '  video_frame = JSON_iteration - annotations_start_offset',
    '',
    'BOUNDING BOX CONVERSION:',
    '  JSON: [[x1, y1], [x2, y2]] (pixel coordinates)',
    '  YOLO: class_id center_x center_y width height (normalized 0-1)',
    '',
    'VALIDATION:',
    '  - Boxes with invalid order (x1 >= x2 or y1 >= y2) rejected',
    '  - Boxes out of frame boundaries rejected',
    '  - Pedestrian and bicycle objects excluded',
    '',
    '='*80
])

report_path = os.path.join(PILOT_OUTPUT_DIR, 'audit_report.txt')
with open(report_path, 'w') as f:
    f.write('\n'.join(report_lines))

print('\n'.join(report_lines))
print()
print(f'Audit report saved to: {report_path}')
print(f'Dataset created at: {PILOT_OUTPUT_DIR}')
print()
print('='*80)
print('PILOT DATASET CREATION COMPLETE')
print('='*80)
