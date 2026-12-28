import zipfile
import os
import csv
import json
import yaml
import cv2
from io import StringIO
from collections import defaultdict

ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('PILOT DATASET DEBUG DIAGNOSTIC')
print('='*80)
print()

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    
    # TASK 1: Check annotation_classes.yaml for correct class mapping
    print('TASK 1: ANNOTATION CLASSES YAML INSPECTION')
    print('-'*80)
    
    with zf.open('annotation_classes.yaml') as f:
        classes_yaml = yaml.safe_load(f.read().decode('utf-8'))
    
    print('All classes in YAML:')
    for class_id, class_name in classes_yaml['names'].items():
        print(f'  {class_id}: {class_name}')
    print()
    
    # Find Motorcycle tag
    motorcycle_tag = None
    rider_tag = None
    for class_id, class_name in classes_yaml['names'].items():
        if 'motorcycle' in class_name.lower():
            motorcycle_tag = int(class_id)
        if 'rider' in class_name.lower():
            rider_tag = int(class_id)
    
    print(f'Motorcycle tag: {motorcycle_tag}')
    print(f'Rider tag: {rider_tag}')
    print()
    
    # TASK 2: Check video selection logic
    print('TASK 2: VIDEO SELECTION DIAGNOSTIC')
    print('-'*80)
    
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    print(f'Total synthetic videos in CSV: {len(synth_rows)}')
    
    # Group by type and weather
    type_weather_groups = defaultdict(list)
    for row in synth_rows:
        key = (row.get('type', ''), row.get('weather', ''))
        type_weather_groups[key].append(row)
    
    print(f'Number of type-weather groups: {len(type_weather_groups)}')
    print()
    
    # Simulate the selection logic
    selected_samples = []
    for (acc_type, weather), rows in type_weather_groups.items():
        if len(selected_samples) < 100:
            selected_samples.append(rows[0])
    
    print(f'Videos selected by group logic: {len(selected_samples)}')
    print(f'Reason: Only {len(type_weather_groups)} unique type-weather combinations exist')
    print()
    
    # Alternative selection: just pick 100 random videos
    import random
    random.seed(42)
    random_samples = random.sample(synth_rows, min(100, len(synth_rows)))
    print(f'Random selection would give: {len(random_samples)} videos')
    print()
    
    # TASK 3: Diagnose frame extraction for 3 videos
    print('TASK 3: FRAME EXTRACTION DIAGNOSTIC (3 videos)')
    print('-'*80)
    
    # Get JSON mapping
    all_json_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]
    json_by_basename = {}
    for json_path in actual_annotation_files:
        basename = json_path.split('/')[-1]
        json_by_basename[basename] = json_path
    
    # Test 3 videos
    test_videos = random_samples[:3]
    
    for i, sample in enumerate(test_videos):
        video_name = sample.get('rgb_path').split('/')[-1]
        video_path = sample.get('rgb_path')
        
        print(f'\nTest video {i+1}: {video_name}')
        print(f'  Full path: {video_path}')
        
        # Check if video exists in ZIP
        video_in_zip = video_path in zf.namelist()
        print(f'  Video in ZIP: {video_in_zip}')
        
        if not video_in_zip:
            print(f'  ERROR: Video path not found in ZIP')
            continue
        
        # Get JSON
        expected_json_name = video_name.replace('.mp4', '.json')
        json_in_zip = expected_json_name in json_by_basename
        print(f'  JSON in ZIP: {json_in_zip}')
        
        if not json_in_zip:
            print(f'  ERROR: JSON not found')
            continue
        
        json_path = json_by_basename[expected_json_name]
        offset = int(sample.get('annotations_start_offset', 0))
        video_width = int(sample.get('width', 0))
        video_height = int(sample.get('height', 0))
        total_frames = int(sample.get('no_frames', 0))
        
        print(f'  Offset: {offset}')
        print(f'  Video size: {video_width}x{video_height}')
        print(f'  Total frames: {total_frames}')
        
        # Read JSON
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
            
            if 'base' in data:
                print(f'  JSON base iterations: {len(data["base"])}')
                
                # Check first iteration
                first_iter = data['base'][0]
                iter_num = first_iter.get('iteration', 0)
                video_frame_idx = iter_num - offset
                
                print(f'  First JSON iteration: {iter_num}')
                print(f'  Calculated video frame: {video_frame_idx}')
                print(f'  Frame in bounds: {0 <= video_frame_idx < total_frames}')
                
                # Check objects
                objects = first_iter.get('objects', [])
                print(f'  Objects in first iteration: {len(objects)}')
                
                # Check class tags
                tags = [obj.get('tag') for obj in objects]
                print(f'  Sample tags: {tags[:5]}')
                
                # Check if any objects match our target classes
                target_tags = [2, 3, 4, 13, 29]  # Car, Truck, Bus, Rider, Van
                matching = [t for t in tags if t in target_tags]
                print(f'  Objects matching target classes: {len(matching)}')
                
                # Check excluded classes
                excluded_tags = [8, 19]  # Pedestrian, Bicycle
                excluded = [t for t in tags if t in excluded_tags]
                print(f'  Excluded objects (pedestrian/bicycle): {len(excluded)}')
            
        except Exception as e:
            print(f'  ERROR reading JSON: {e}')
        
        # Try to actually extract a frame
        print(f'\n  Attempting frame extraction...')
        try:
            temp_video_path = f'temp_test_{video_name}'
            with zf.open(video_path) as f:
                with open(temp_video_path, 'wb') as temp_f:
                    temp_f.write(f.read())
            
            cap = cv2.VideoCapture(temp_video_path)
            if cap.isOpened():
                actual_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                print(f'  OpenCV reports: {actual_width}x{actual_height}, {actual_total_frames} frames')
                
                # Try to read first frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                print(f'  First frame read: {ret}, shape: {frame.shape if ret else "N/A"}')
                
                # Try to read calculated frame
                if 'base' in data:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
                    ret, frame = cap.read()
                    print(f'  Frame {video_frame_idx} read: {ret}, shape: {frame.shape if ret else "N/A"}')
                
                cap.release()
            else:
                print(f'  ERROR: OpenCV could not open video')
            
            os.remove(temp_video_path)
            
        except Exception as e:
            print(f'  ERROR in frame extraction: {e}')
            import traceback
            traceback.print_exc()

print()
print('='*80)
print('DIAGNOSTIC COMPLETE')
print('='*80)
