import zipfile
import os
import csv
import json
import yaml
from io import StringIO
from collections import defaultdict, Counter

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('SYNTHETIC ANNOTATION YOLO FEASIBILITY AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: Read annotation_classes.yaml
    print('TASK 1: ANNOTATION CLASSES YAML')
    print('-'*80)
    
    try:
        with zf.open('annotation_classes.yaml') as f:
            classes_yaml = yaml.safe_load(f.read().decode('utf-8'))
            print(f'Class names mapping:')
            if 'names' in classes_yaml:
                for class_id, class_name in classes_yaml['names'].items():
                    print(f'  {class_id}: {class_name}')
            else:
                print(f'  Keys: {list(classes_yaml.keys())}')
                print(f'  Content: {classes_yaml}')
    except Exception as e:
        print(f'Error reading YAML: {e}')
    print()
    
    # TASK 2: Select diverse JSON samples
    print('TASK 2: SELECTING DIVERSE JSON SAMPLES')
    print('-'*80)
    
    # Read metadata-synthetic.csv to get variety
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    # Group by accident type and weather
    type_weather_groups = defaultdict(list)
    for row in synth_rows:
        key = (row.get('type', ''), row.get('weather', ''))
        type_weather_groups[key].append(row)
    
    # Select samples from different groups
    selected_samples = []
    for (acc_type, weather), rows in type_weather_groups.items():
        if len(selected_samples) < 20:
            selected_samples.append(rows[0])
    
    print(f'Selected {len(selected_samples)} diverse samples')
    for i, sample in enumerate(selected_samples):
        print(f'  {i+1}. Type: {sample.get("type")}, Weather: {sample.get("weather")}, Video: {sample.get("rgb_path").split("/")[-1]}')
    print()
    
    # TASK 3: Get actual JSON paths
    print('TASK 3: MATCHING SAMPLES TO JSON FILES')
    print('-'*80)
    
    all_json_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]
    
    json_by_basename = {}
    for json_path in actual_annotation_files:
        basename = json_path.split('/')[-1]
        json_by_basename[basename] = json_path
    
    matched_samples = []
    for sample in selected_samples:
        annot_path = sample.get('annotations_path', '')
        expected_json_name = annot_path.replace('.gz', '').split('/')[-1]
        
        if expected_json_name in json_by_basename:
            matched_samples.append({
                'sample': sample,
                'json_path': json_by_basename[expected_json_name],
                'json_name': expected_json_name
            })
    
    print(f'Matched {len(matched_samples)} samples to JSON files')
    print()
    
    # TASK 4: Inspect JSON structure in detail
    print('TASK 4: DETAILED JSON STRUCTURE ANALYSIS')
    print('-'*80)
    
    for i, match in enumerate(matched_samples[:10]):
        json_path = match['json_path']
        sample = match['sample']
        
        print(f'\nSample {i+1}: {sample.get("type")} / {sample.get("weather")}')
        print(f'  JSON: {json_path}')
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                
                # Analyze base (iterations)
                if 'base' in data:
                    base = data['base']
                    print(f'  base: list[{len(base)}] iterations')
                    if base:
                        first_iter = base[0]
                        print(f'    First iteration: {first_iter.get("iteration")}')
                        print(f'    Objects in first iteration: {len(first_iter.get("objects", []))}')
                        
                        # Analyze object structure
                        if 'objects' in first_iter:
                            obj = first_iter['objects'][0] if first_iter['objects'] else None
                            if obj:
                                print(f'    Object keys: {list(obj.keys())}')
                                print(f'    Sample object tag: {obj.get("tag")}')
                                print(f'    Sample object id: {obj.get("id")}')
                                if '2d_bbox' in obj:
                                    bbox = obj['2d_bbox']
                                    print(f'    Sample 2d_bbox: {bbox}')
                
                # Analyze collision
                if 'collision' in data:
                    collision = data['collision']
                    print(f'  collision: list[{len(collision)}] events')
                    if collision:
                        first_coll = collision[0]
                        print(f'    First collision iteration: {first_coll.get("iteration")}')
                        print(f'    Collision bbox: {first_coll.get("collision_bbox")}')
                        print(f'    Collision IDs: {first_coll.get("ids")}')
                
                # Analyze sensor
                if 'sensor' in data:
                    sensor = data['sensor']
                    print(f'  sensor: camera info')
                    if isinstance(sensor, dict):
                        print(f'    Sensor keys: {list(sensor.keys())}')
                
        except Exception as e:
            print(f'  ERROR: {e}')
    
    print()
    
    # TASK 5: Analyze 2d_bbox format
    print('TASK 5: 2D_BBOX FORMAT ANALYSIS')
    print('-'*80)
    
    # Collect all 2d_bbox samples
    all_bboxes = []
    for match in matched_samples[:5]:
        json_path = match['json_path']
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                if 'base' in data:
                    for iter_data in data['base'][:3]:  # Check first 3 iterations
                        for obj in iter_data.get('objects', []):
                            if '2d_bbox' in obj:
                                bbox = obj['2d_bbox']
                                all_bboxes.append(bbox)
        except:
            pass
    
    print(f'Collected {len(all_bboxes)} bounding box samples')
    print()
    
    if all_bboxes:
        print('Sample bounding boxes:')
        for i, bbox in enumerate(all_bboxes[:10]):
            print(f'  {i+1}. {bbox}')
        print()
        
        # Analyze bbox format
        print('Bounding box analysis:')
        # Check if format is [[x1, y1], [x2, y2]] or [x, y, w, h]
        sample_bbox = all_bboxes[0]
        if isinstance(sample_bbox, list):
            if len(sample_bbox) == 2 and all(isinstance(p, list) for p in sample_bbox):
                print('  Format: [[x1, y1], [x2, y2]] (corner points)')
            elif len(sample_bbox) == 4:
                print('  Format: [x, y, w, h] or [x1, y1, x2, y2]')
            else:
                print(f'  Format: Unknown (length {len(sample_bbox)})')
        
        # Check coordinate ranges
        all_coords = []
        for bbox in all_bboxes:
            if isinstance(bbox, list):
                for coord in bbox:
                    if isinstance(coord, list):
                        all_coords.extend(coord)
                    else:
                        all_coords.append(coord)
        
        if all_coords:
            print(f'  Coordinate range: {min(all_coords)} to {max(all_coords)}')
            if max(all_coords) > 2000:
                print('  Coordinates appear to be PIXEL values')
            elif max(all_coords) <= 1.0:
                print('  Coordinates appear to be NORMALIZED (0-1)')
    print()
    
    # TASK 6: Analyze iteration vs frame alignment
    print('TASK 6: ITERATION VS FRAME ALIGNMENT')
    print('-'*80)
    
    for match in matched_samples[:3]:
        sample = match['sample']
        json_path = match['json_path']
        
        video_frames = int(sample.get('no_frames', 0))
        accident_frame = int(sample.get('accident_frame', 0))
        annot_offset = sample.get('annotations_start_offset', '')
        
        print(f'\nVideo: {sample.get("rgb_path").split("/")[-1]}')
        print(f'  Total frames: {video_frames}')
        print(f'  Accident frame: {accident_frame}')
        print(f'  Annotation offset: {annot_offset}')
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                
                if 'base' in data:
                    iterations = len(data['base'])
                    print(f'  JSON iterations: {iterations}')
                    
                    if 'base' in data and data['base']:
                        first_iter = data['base'][0].get('iteration', 0)
                        last_iter = data['base'][-1].get('iteration', 0)
                        print(f'  Iteration range: {first_iter} to {last_iter}')
                        
                        if annot_offset:
                            try:
                                offset_val = int(annot_offset)
                                print(f'  Expected frame alignment: iteration + {offset_val} = video frame')
                            except:
                                pass
                
        except Exception as e:
            print(f'  ERROR: {e}')
    
    print()
    
    # TASK 7: Analyze collision structure
    print('TASK 7: COLLISION STRUCTURE ANALYSIS')
    print('-'*80)
    
    collision_samples = []
    for match in matched_samples[:5]:
        json_path = match['json_path']
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                if 'collision' in data and data['collision']:
                    collision_samples.append(data['collision'][0])
        except:
            pass
    
    print(f'Collected {len(collision_samples)} collision samples')
    print()
    
    if collision_samples:
        print('Collision structure analysis:')
        for i, coll in enumerate(collision_samples[:3]):
            print(f'  Sample {i+1}:')
            print(f'    Keys: {list(coll.keys())}')
            print(f'    Iteration: {coll.get("iteration")}')
            print(f'    BBox: {coll.get("collision_bbox")}')
            print(f'    IDs: {coll.get("ids")}')
    print()
    
    # TASK 8: Estimate total annotated frames and objects
    print('TASK 8: TOTAL ANNOTATED FRAMES AND OBJECTS ESTIMATE')
    print('-'*80)
    
    total_iterations = 0
    total_objects = 0
    total_collisions = 0
    
    # Sample all JSON files for statistics
    sample_jsons = actual_annotation_files[:100]  # Sample 100 for estimation
    for json_path in sample_jsons:
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                
                if 'base' in data:
                    total_iterations += len(data['base'])
                    for iter_data in data['base']:
                        total_objects += len(iter_data.get('objects', []))
                
                if 'collision' in data:
                    total_collisions += len(data['collision'])
        except:
            pass
    
    # Extrapolate to full dataset
    total_json_files = len(actual_annotation_files)
    multiplier = total_json_files / len(sample_jsons)
    
    est_total_iterations = int(total_iterations * multiplier)
    est_total_objects = int(total_objects * multiplier)
    est_total_collisions = int(total_collisions * multiplier)
    
    print(f'Based on {len(sample_jsons)} sampled JSON files:')
    print(f'  Estimated total iterations (frames): {est_total_iterations:,}')
    print(f'  Estimated total object annotations: {est_total_objects:,}')
    print(f'  Estimated total collision events: {est_total_collisions:,}')
    print()

print()
print('='*80)
print('AUDIT COMPLETE')
print('='*80)
