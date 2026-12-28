import zipfile
import os
import csv
import json
import cv2
import numpy as np
from io import StringIO
from collections import defaultdict

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('SYNTHETIC ANNOTATION VISUAL VALIDATION')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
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
    
    # Select 5 diverse videos
    type_weather_groups = defaultdict(list)
    for row in synth_rows:
        key = (row.get('type', ''), row.get('weather', ''))
        type_weather_groups[key].append(row)
    
    selected_samples = []
    for (acc_type, weather), rows in type_weather_groups.items():
        if len(selected_samples) < 5:
            selected_samples.append(rows[0])
    
    print(f'Selected {len(selected_samples)} videos for visual validation')
    for i, sample in enumerate(selected_samples):
        print(f'  {i+1}. {sample.get("type")} / {sample.get("weather")} - {sample.get("rgb_path").split("/")[-1]}')
    print()
    
    # Create output folder
    audit_folder = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\audit_visual_validation'
    os.makedirs(audit_folder, exist_ok=True)
    
    # Process each video
    for i, sample in enumerate(selected_samples):
        video_name = sample.get('rgb_path').split('/')[-1]
        video_path = sample.get('rgb_path')
        
        print(f'\nProcessing {i+1}/5: {video_name}')
        
        # Get JSON
        expected_json_name = video_name.replace('.mp4', '.json')
        if expected_json_name not in json_by_basename:
            print(f'  JSON not found: {expected_json_name}')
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
            
            # Get collision iteration
            coll_iteration = None
            coll_ids = []
            if 'collision' in data and data['collision']:
                coll_iteration = data['collision'][0].get('iteration', 0)
                coll_ids = data['collision'][0].get('ids', [])
            
            # Select 5 iterations to visualize
            iterations_to_check = []
            
            if 'base' in data and data['base']:
                base_iterations = [b['iteration'] for b in data['base']]
                
                # Add collision iteration
                if coll_iteration and coll_iteration in base_iterations:
                    iterations_to_check.append(coll_iteration)
                
                # Add iterations before and after collision
                if coll_iteration:
                    for delta in [-20, -10, 10, 20]:
                        target_iter = coll_iteration + delta
                        if target_iter in base_iterations:
                            iterations_to_check.append(target_iter)
                
                # Fill with evenly spaced iterations if needed
                while len(iterations_to_check) < 5 and base_iterations:
                    idx = len(iterations_to_check) * len(base_iterations) // 5
                    if idx < len(base_iterations):
                        iterations_to_check.append(base_iterations[idx])
                    else:
                        break
                
                iterations_to_check = sorted(list(set(iterations_to_check)))[:5]
            
            print(f'  Selected iterations: {iterations_to_check}')
            
            # Extract video to temp file for OpenCV
            temp_video_path = os.path.join(audit_folder, f'temp_{video_name}')
            with zf.open(video_path) as f:
                with open(temp_video_path, 'wb') as temp_f:
                    temp_f.write(f.read())
            
            # Open video
            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                print(f'  Could not open video')
                os.remove(temp_video_path)
                continue
            
            annotated_frames = []
            
            for iter_num in iterations_to_check:
                # Convert iteration to video frame
                video_frame_idx = iter_num - offset
                
                if video_frame_idx < 0 or video_frame_idx >= total_frames:
                    print(f'  Frame {video_frame_idx} out of bounds (0-{total_frames-1})')
                    continue
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    print(f'  Could not read frame {video_frame_idx}')
                    continue
                
                # Find objects at this iteration
                frame_objects = []
                for iter_data in data['base']:
                    if iter_data.get('iteration') == iter_num:
                        frame_objects = iter_data.get('objects', [])
                        break
                
                # Draw bounding boxes
                frame_copy = frame.copy()
                
                for obj in frame_objects:
                    bbox = obj.get('2d_bbox', [])
                    obj_id = obj.get('id', '?')
                    tag = obj.get('tag', '?')
                    
                    if len(bbox) == 2 and all(isinstance(p, list) for p in bbox):
                        x1, y1 = bbox[0]
                        x2, y2 = bbox[1]
                        
                        # Choose color based on whether this is a collision vehicle
                        if obj_id in coll_ids:
                            color = (0, 0, 255)  # Red for collision vehicles
                            label = f'COLLISION ID={obj_id}'
                        else:
                            color = (0, 255, 0)  # Green for other objects
                            label = f'ID={obj_id} TAG={tag}'
                        
                        cv2.rectangle(frame_copy, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(frame_copy, label, (int(x1), max(0, int(y1)-10)), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                # Add frame info
                cv2.putText(frame_copy, f'Video Frame: {video_frame_idx}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame_copy, f'JSON Iter: {iter_num}', (10, 55), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame_copy, f'Offset: {offset}', (10, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if iter_num == coll_iteration:
                    cv2.putText(frame_copy, 'COLLISION FRAME', (10, 110), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                annotated_frames.append(frame_copy)
            
            cap.release()
            os.remove(temp_video_path)
            
            # Create contact sheet
            if annotated_frames:
                contact_sheet = np.hstack(annotated_frames)
                output_path = os.path.join(audit_folder, f'{video_name}_validation.jpg')
                cv2.imwrite(output_path, contact_sheet)
                print(f'  Saved: {output_path}')
            else:
                print(f'  No frames generated')
        
        except Exception as e:
            print(f'  Error: {e}')
            import traceback
            traceback.print_exc()

print()
print('='*80)
print('VISUAL VALIDATION COMPLETE')
print('='*80)
print(f'Output saved to: {audit_folder}')
