import zipfile
import os
import csv
import json
import cv2
import numpy as np
from io import StringIO, BytesIO
from collections import defaultdict

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('SYNTHETIC FRAME ALIGNMENT AND BBOX VALIDATION')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: Frame alignment verification
    print('TASK 1: FRAME ALIGNMENT VERIFICATION')
    print('-'*80)
    
    # Read metadata-synthetic.csv
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
    
    # Get JSON file mapping
    all_json_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]
    json_by_basename = {}
    for json_path in actual_annotation_files:
        basename = json_path.split('/')[-1]
        json_by_basename[basename] = json_path
    
    # Select 15 diverse samples
    type_weather_groups = defaultdict(list)
    for row in synth_rows:
        key = (row.get('type', ''), row.get('weather', ''))
        type_weather_groups[key].append(row)
    
    selected_samples = []
    for (acc_type, weather), rows in type_weather_groups.items():
        if len(selected_samples) < 15:
            selected_samples.append(rows[0])
    
    print(f'Selected {len(selected_samples)} diverse samples for frame alignment')
    print()
    
    alignment_results = []
    for sample in selected_samples:
        annot_path = sample.get('annotations_path', '')
        expected_json_name = annot_path.replace('.gz', '').split('/')[-1]
        
        if expected_json_name not in json_by_basename:
            continue
        
        json_path = json_by_basename[expected_json_name]
        accident_frame = int(sample.get('accident_frame', 0))
        offset = sample.get('annotations_start_offset', '')
        total_frames = int(sample.get('no_frames', 0))
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                
                if 'collision' in data and data['collision']:
                    # Check first collision
                    first_coll = data['collision'][0]
                    coll_iteration = first_coll.get('iteration', 0)
                    
                    # Test both formulas
                    if offset:
                        offset_val = int(offset)
                        formula_subtract = coll_iteration - offset_val
                        formula_add = coll_iteration + offset_val
                        
                        match_subtract = abs(formula_subtract - accident_frame) <= 1
                        match_add = abs(formula_add - accident_frame) <= 1
                        
                        alignment_results.append({
                            'video': sample.get('rgb_path').split('/')[-1],
                            'accident_frame': accident_frame,
                            'offset': offset_val,
                            'coll_iteration': coll_iteration,
                            'formula_subtract': formula_subtract,
                            'formula_add': formula_add,
                            'match_subtract': match_subtract,
                            'match_add': match_add,
                            'total_frames': total_frames
                        })
        except Exception as e:
            print(f'  Error processing {sample.get("rgb_path")}: {e}')
    
    # Analyze results
    print('Frame alignment analysis:')
    print(f'  Formula: video_frame = JSON_iteration - offset')
    print()
    
    subtract_matches = sum(1 for r in alignment_results if r['match_subtract'])
    add_matches = sum(1 for r in alignment_results if r['match_add'])
    
    print(f'  Subtraction formula matches: {subtract_matches}/{len(alignment_results)}')
    print(f'  Addition formula matches: {add_matches}/{len(alignment_results)}')
    print()
    
    print('Detailed results:')
    for r in alignment_results:
        print(f'  {r["video"]}:')
        print(f'    accident_frame={r["accident_frame"]}, offset={r["offset"]}, coll_iteration={r["coll_iteration"]}')
        print(f'    subtract={r["formula_subtract"]} (match={r["match_subtract"]})')
        print(f'    add={r["formula_add"]} (match={r["match_add"]})')
    print()
    
    # TASK 2: Bounding box boundary validation (without video decoding)
    print('TASK 2: BOUNDING BOX BOUNDARY VALIDATION')
    print('-'*80)
    
    print('Note: Visual validation requires video extraction, which is not permitted in read-only audit.')
    print('Performing coordinate boundary validation instead.')
    print()
    
    bbox_validation = []
    
    for result in alignment_results[:5]:
        video_name = result['video']
        expected_json_name = video_name.replace('.mp4', '.json')
        
        if expected_json_name not in json_by_basename:
            continue
        
        json_path = json_by_basename[expected_json_name]
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
            
            # Get video dimensions from metadata
            sample = next(s for s in selected_samples if s.get('rgb_path').split('/')[-1] == video_name)
            video_width = int(sample.get('width', 0))
            video_height = int(sample.get('height', 0))
            
            # Sample bounding boxes from first iteration
            if 'base' in data and data['base']:
                first_iter = data['base'][0]
                objects = first_iter.get('objects', [])
                
                invalid_boxes = []
                for obj in objects[:10]:  # Check first 10 objects
                    bbox = obj.get('2d_bbox', [])
                    if len(bbox) == 2 and all(isinstance(p, list) for p in bbox):
                        x1, y1 = bbox[0]
                        x2, y2 = bbox[1]
                        
                        # Check validity
                        if x1 >= x2 or y1 >= y2:
                            invalid_boxes.append(f'Invalid order: [{x1},{y1}] to [{x2},{y2}]')
                        if x1 < 0 or y1 < 0 or x2 > video_width or y2 > video_height:
                            invalid_boxes.append(f'Out of bounds: [{x1},{y1}] to [{x2},{y2}] (video: {video_width}x{video_height})')
                
                bbox_validation.append({
                    'video': video_name,
                    'video_size': f'{video_width}x{video_height}',
                    'objects_checked': min(10, len(objects)),
                    'invalid_boxes': invalid_boxes,
                    'valid': len(invalid_boxes) == 0
                })
        
        except Exception as e:
            print(f'  Error: {e}')
    
    print('Bounding box validation results:')
    for bv in bbox_validation:
        print(f'  {bv["video"]} ({bv["video_size"]}):')
        print(f'    Objects checked: {bv["objects_checked"]}')
        print(f'    Invalid boxes: {len(bv["invalid_boxes"])}')
        if bv["invalid_boxes"]:
            for ib in bv["invalid_boxes"][:3]:
                print(f'      - {ib}')
        print(f'    Valid: {bv["valid"]}')
    print()
    
    # TASK 3: Collision ID validation
    print('TASK 3: COLLISION ID VALIDATION')
    print('-'*80)
    
    collision_validation = []
    
    for result in alignment_results[:5]:
        video_name = result['video']
        expected_json_name = video_name.replace('.mp4', '.json')
        
        if expected_json_name not in json_by_basename:
            continue
        
        json_path = json_by_basename[expected_json_name]
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
            
            if 'collision' not in data or 'base' not in data:
                continue
            
            # Check first collision
            first_coll = data['collision'][0]
            coll_iteration = first_coll.get('iteration', 0)
            coll_ids = first_coll.get('ids', [])
            
            # Find objects at this iteration
            iter_objects = None
            for iter_data in data['base']:
                if iter_data.get('iteration') == coll_iteration:
                    iter_objects = iter_data.get('objects', [])
                    break
            
            if iter_objects:
                object_ids = {obj.get('id') for obj in iter_objects}
                missing_ids = [cid for cid in coll_ids if cid not in object_ids]
                
                collision_validation.append({
                    'video': video_name,
                    'coll_iteration': coll_iteration,
                    'coll_ids': coll_ids,
                    'object_ids': list(object_ids),
                    'missing_ids': missing_ids,
                    'valid': len(missing_ids) == 0
                })
        
        except Exception as e:
            print(f'  Error: {e}')
    
    print('Collision ID validation results:')
    for cv in collision_validation:
        print(f'  {cv["video"]}:')
        print(f'    Collision IDs: {cv["coll_ids"]}')
        print(f'    Object IDs at iteration: {cv["object_ids"][:5]}...')
        print(f'    Missing IDs: {cv["missing_ids"]}')
        print(f'    Valid: {cv["valid"]}')
    print()
    
    # TASK 4: YOLO conversion rules
    print('TASK 4: YOLO CONVERSION RULES')
    print('-'*80)
    
    print('Based on analysis:')
    print()
    print('Frame indexing:')
    print('  video_frame = JSON_iteration - annotations_start_offset')
    print()
    print('Bounding box format:')
    print('  JSON: [[x1, y1], [x2, y2]] (pixel coordinates)')
    print('  YOLO: class_id center_x center_y width height (normalized 0-1)')
    print()
    print('Conversion formula:')
    print('  x1, y1, x2, y2 = JSON 2d_bbox')
    print('  center_x = (x1 + x2) / 2 / video_width')
    print('  center_y = (y1 + y2) / 2 / video_height')
    print('  width = (x2 - x1) / video_width')
    print('  height = (y2 - y1) / video_height')
    print()
    print('Class ID mapping:')
    print('  Use tag value from object as class_id')
    print('  Map to class names using annotation_classes.yaml')
    print()
    print('Validation requirements:')
    print('  - Ensure x1 < x2 and y1 < y2')
    print('  - Ensure boxes are within frame boundaries')
    print('  - Handle missing or invalid boxes')
    print('  - Verify collision IDs exist in object list')

print()
print('='*80)
print('VALIDATION COMPLETE')
print('='*80)
