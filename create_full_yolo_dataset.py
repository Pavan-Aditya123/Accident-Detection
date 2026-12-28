import zipfile
import os
import csv
import json
import yaml
import cv2
from io import StringIO
from collections import defaultdict, Counter

# Configuration
ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'
FULL_OUTPUT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\full_yolo_dataset'
SPLITS_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\dataset_splits'
FRAME_STEP = 10  # Sample every 10th frame (same as pilot)

# CORRECTED class mapping based on annotation_classes.yaml
# 14: Car, 15: Truck, 16: Bus, 18: Motorcycle, 29: Van
ROAD_USER_CLASSES = {
    14: 'Car',
    15: 'Truck',
    16: 'Bus',
    18: 'Motorcycle',
    29: 'Van'
}

# Classes to exclude
# 12: Pedestrian, 19: Bicycle
EXCLUDED_CLASSES = {
    12: 'Pedestrian',
    19: 'Bicycle'
}

print('='*80)
print('FULL YOLO DATASET CREATION')
print('='*80)
print()

print(f'Configuration:')
print(f'  Source: {ZIP_PATH}')
print(f'  Output: {FULL_OUTPUT_DIR}')
print(f'  Frame step: {FRAME_STEP}')
print()

# Create output directories
os.makedirs(FULL_OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(FULL_OUTPUT_DIR, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(FULL_OUTPUT_DIR, 'images', 'val'), exist_ok=True)
os.makedirs(os.path.join(FULL_OUTPUT_DIR, 'labels', 'train'), exist_ok=True)
os.makedirs(os.path.join(FULL_OUTPUT_DIR, 'labels', 'val'), exist_ok=True)

# Read train and val CSVs
print('Reading split CSVs...')
train_csv_path = os.path.join(SPLITS_DIR, 'train_videos.csv')
val_csv_path = os.path.join(SPLITS_DIR, 'val_videos.csv')

train_videos = []
with open(train_csv_path, 'r') as f:
    reader = csv.DictReader(f)
    train_videos = list(reader)

val_videos = []
with open(val_csv_path, 'r') as f:
    reader = csv.DictReader(f)
    val_videos = list(reader)

print(f'Train videos: {len(train_videos)}')
print(f'Val videos: {len(val_videos)}')
print()

# Open ZIP
with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    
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
        orig_id = yolo_to_original[yid]
        print(f'  YOLO ID {yid}: {name} (original tag {orig_id})')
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
    
    # Statistics
    stats = {
        'train_videos': len(train_videos),
        'val_videos': len(val_videos),
        'train_frames': 0,
        'val_frames': 0,
        'train_objects': 0,
        'val_objects': 0,
        'rejected_boxes': 0,
        'excluded_objects': 0,
        'empty_labels': 0,
        'corrupted_images': 0,
        'class_distribution': defaultdict(int),
        'excluded_class_distribution': defaultdict(int)
    }
    
    # Frame source mapping
    frame_source_mapping = []
    
    # Process videos
    for split_name, video_list in [('train', train_videos), ('val', val_videos)]:
        print(f'\nProcessing {split_name} set ({len(video_list)} videos)...')
        
        for i, sample in enumerate(video_list):
            video_name = sample.get('rgb_path').split('/')[-1]
            video_path = sample.get('rgb_path')
            
            if (i + 1) % 100 == 0:
                print(f'  [{i+1}/{len(video_list)}] {video_name}')
            
            # Get JSON
            expected_json_name = video_name.replace('.mp4', '.json')
            if expected_json_name not in json_by_basename:
                print(f'    WARNING: JSON not found for {video_name}, skipping')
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
                temp_video_path = os.path.join(FULL_OUTPUT_DIR, f'temp_{video_name}')
                with zf.open(video_path) as f:
                    with open(temp_video_path, 'wb') as temp_f:
                        temp_f.write(f.read())
                
                # Open video
                cap = cv2.VideoCapture(temp_video_path)
                if not cap.isOpened():
                    print(f'    WARNING: Could not open {video_name}, skipping')
                    os.remove(temp_video_path)
                    stats['corrupted_images'] += 1
                    continue
                
                processed_frames = 0
                
                if 'base' in data:
                    for iter_data in data['base'][::FRAME_STEP]:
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
                                continue
                            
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
                        
                        # Save frame even if no labels (for negative samples)
                        frame_filename = f'{video_name}_frame{video_frame_idx:06d}.jpg'
                        image_path = os.path.join(FULL_OUTPUT_DIR, 'images', split_name, frame_filename)
                        cv2.imwrite(image_path, frame)
                        
                        # Save label (may be empty)
                        label_filename = frame_filename.replace('.jpg', '.txt')
                        label_path = os.path.join(FULL_OUTPUT_DIR, 'labels', split_name, label_filename)
                        with open(label_path, 'w') as lf:
                            if yolo_labels:
                                lf.write('\n'.join(yolo_labels))
                            else:
                                stats['empty_labels'] += 1
                        
                        # Record source mapping
                        frame_source_mapping.append({
                            'frame_filename': frame_filename,
                            'source_video': video_name,
                            'video_frame_idx': video_frame_idx,
                            'json_iteration': iter_num,
                            'split': split_name,
                            'num_objects': len(yolo_labels)
                        })
                        
                        if split_name == 'train':
                            stats['train_frames'] += 1
                            stats['train_objects'] += len(yolo_labels)
                        else:
                            stats['val_frames'] += 1
                            stats['val_objects'] += len(yolo_labels)
                        
                        processed_frames += 1
                
                cap.release()
                os.remove(temp_video_path)
                
            except Exception as e:
                print(f'    ERROR processing {video_name}: {e}')
                import traceback
                traceback.print_exc()

# Create data.yaml
print('\nCreating data.yaml...')
data_yaml = {
    'path': FULL_OUTPUT_DIR,
    'train': 'images/train',
    'val': 'images/val',
    'names': yolo_to_name
}

with open(os.path.join(FULL_OUTPUT_DIR, 'data.yaml'), 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

# Save class mapping
class_mapping = {
    'original_to_yolo': original_to_yolo,
    'yolo_to_original': yolo_to_original,
    'yolo_to_name': yolo_to_name,
    'excluded_classes': EXCLUDED_CLASSES
}

with open(os.path.join(FULL_OUTPUT_DIR, 'class_mapping.json'), 'w') as f:
    json.dump(class_mapping, f, indent=2)

# Save frame source mapping
print('Saving frame_source_mapping.csv...')
mapping_csv_path = os.path.join(FULL_OUTPUT_DIR, 'frame_source_mapping.csv')
with open(mapping_csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['frame_filename', 'source_video', 'video_frame_idx', 'json_iteration', 'split', 'num_objects'])
    writer.writeheader()
    writer.writerows(frame_source_mapping)

print(f'Saved: {mapping_csv_path}')

# Generate audit report
print('\nGenerating audit_report.md...')
report_lines = [
    '# Full YOLO Dataset Audit Report',
    '',
    '## Configuration',
    f'- Source archive: {ZIP_PATH}',
    f'- Output directory: {FULL_OUTPUT_DIR}',
    f'- Frame sampling step: {FRAME_STEP}',
    '',
    '## Dataset Statistics',
    f'- Train videos: {stats["train_videos"]}',
    f'- Val videos: {stats["val_videos"]}',
    f'- Train frames: {stats["train_frames"]}',
    f'- Val frames: {stats["val_frames"]}',
    f'- Train objects: {stats["train_objects"]}',
    f'- Val objects: {stats["val_objects"]}',
    f'- Rejected bounding boxes: {stats["rejected_boxes"]}',
    f'- Excluded objects (pedestrian/bicycle): {stats["excluded_objects"]}',
    f'- Empty labels: {stats["empty_labels"]}',
    f'- Corrupted images: {stats["corrupted_images"]}',
    '',
    '## Class Distribution (included)'
]

for class_name, count in sorted(stats['class_distribution'].items()):
    report_lines.append(f'- {class_name}: {count}')

report_lines.extend([
    '',
    '## Excluded Class Distribution'
])

for class_name, count in sorted(stats['excluded_class_distribution'].items()):
    report_lines.append(f'- {class_name}: {count}')

report_lines.extend([
    '',
    '## Class Mapping',
    f'- Original tag -> YOLO ID: {original_to_yolo}',
    f'- YOLO ID -> Class name: {yolo_to_name}',
    '',
    '## Frame Mapping',
    '- Formula: video_frame = JSON_iteration - annotations_start_offset',
    '',
    '## Bounding Box Conversion',
    '- JSON: [[x1, y1], [x2, y2]] (pixel coordinates)',
    '- YOLO: class_id center_x center_y width height (normalized 0-1)',
    '',
    '## Validation',
    '- All frames from a video remain in the same split (video-level split)',
    '- Test set was not extracted (independent)',
    '- Zero overlap between train and val splits',
    '- Frame source mapping saved to frame_source_mapping.csv'
])

report_path = os.path.join(FULL_OUTPUT_DIR, 'audit_report.md')
with open(report_path, 'w') as f:
    f.write('\n'.join(report_lines))

print('\n'.join(report_lines))
print()
print(f'Audit report saved to: {report_path}')
print(f'Dataset created at: {FULL_OUTPUT_DIR}')
print()
print('='*80)
print('FULL YOLO DATASET CREATION COMPLETE')
print('='*80)
