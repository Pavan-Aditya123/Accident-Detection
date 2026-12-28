import zipfile
import os
import csv
import json
from io import StringIO
from collections import defaultdict, Counter

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT SYNTHETIC JSON CORRECTED AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: List all actual .json files in synthetic_videos/annotations/
    print('TASK 1: ACTUAL JSON FILES IN SYNTHETIC_VIDEOS/ANNOTATIONS/')
    print('-'*80)
    
    all_json_files = [n for n in zf.namelist() if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    print(f'Total .json entries in annotations directory: {len(all_json_files)}')
    print()
    
    # The structure is: synthetic_videos/annotations/VIDEO_NAME.json/VIDEO_NAME.json
    # We need the actual file path (the nested one)
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]  # Filter to get the nested JSON files
    print(f'Actual annotation JSON files (nested): {len(actual_annotation_files)}')
    print()
    
    print('First 20 actual JSON file paths:')
    for path in sorted(actual_annotation_files)[:20]:
        print(f'  {path}')
    print()
    
    # Extract basenames
    json_basenames = set()
    for path in actual_annotation_files:
        basename = path.split('/')[-1]
        json_basenames.add(basename)
    
    print(f'Unique JSON basenames: {len(json_basenames)}')
    print()
    
    # TASK 2: Read metadata-synthetic.csv
    print('TASK 2: METADATA-SYNTHETIC.CSV ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
        
        print(f'Total CSV records: {len(synth_rows)}')
        print()
        
        # Extract annotation paths and video names
        csv_data = []
        for row in synth_rows:
            annot_path = row.get('annotations_path', '')
            rgb_path = row.get('rgb_path', '')
            video_name = rgb_path.split('/')[-1] if rgb_path else ''
            
            # Remove .gz from annotation path to get expected JSON name
            if annot_path:
                expected_json_name = annot_path.replace('.gz', '').split('/')[-1]
                csv_data.append({
                    'annot_path': annot_path,
                    'rgb_path': rgb_path,
                    'video_name': video_name,
                    'expected_json_name': expected_json_name
                })
        
        print(f'CSV records with annotation paths: {len(csv_data)}')
        print()
    
    # TASK 3: Match CSV paths with actual JSON basenames
    print('TASK 3: CSV-TO-JSON MATCHING')
    print('-'*80)
    
    exact_matches = 0
    missing = []
    matched_files = set()
    
    for csv_entry in csv_data:
        expected_name = csv_entry['expected_json_name']
        
        if expected_name in json_basenames:
            exact_matches += 1
            # Find the actual full path
            for json_path in actual_annotation_files:
                if json_path.endswith(expected_name):
                    matched_files.add(json_path)
                    break
        else:
            missing.append(csv_entry)
    
    print(f'Exact matches (by basename): {exact_matches}/{len(csv_data)}')
    print(f'Missing annotations: {len(missing)}/{len(csv_data)}')
    print()
    
    # Check for unmatched JSON files
    matched_basenames = set(csv_entry['expected_json_name'] for csv_entry in csv_data if csv_entry['expected_json_name'] in json_basenames)
    unmatched_json = json_basenames - matched_basenames
    
    print(f'Unmatched JSON files (no CSV reference): {len(unmatched_json)}')
    if unmatched_json:
        print(f'  Sample: {list(unmatched_json)[:10]}')
    print()
    
    # TASK 4: Report detailed matching results
    print('TASK 4: DETAILED MATCHING RESULTS')
    print('-'*80)
    
    if missing:
        print(f'Sample missing CSV entries ({len(missing)} total):')
        for i, entry in enumerate(missing[:10]):
            print(f'  {i+1}. Video: {entry["video_name"]}')
            print(f'     Expected JSON: {entry["expected_json_name"]}')
            print(f'     CSV path: {entry["annot_path"]}')
    else:
        print('All CSV annotation paths matched!')
    print()
    
    # TASK 5: Read 10 matched JSON files
    print('TASK 5: READ MATCHED JSON FILES')
    print('-'*80)
    
    samples_to_read = list(matched_files)[:10] if len(matched_files) >= 10 else list(matched_files)
    print(f'Reading {len(samples_to_read)} sample JSON files...')
    print()
    
    for i, json_path in enumerate(samples_to_read):
        print(f'\nSample {i+1}: {json_path}')
        
        try:
            with zf.open(json_path) as f:
                data = json.load(f)
                
                print(f'  JSON root type: {type(data).__name__}')
                
                if isinstance(data, dict):
                    print(f'  Top-level keys: {list(data.keys())}')
                    
                    # Check for frames
                    if 'frames' in data:
                        frames = data['frames']
                        if isinstance(frames, list):
                            print(f'  Frames: {len(frames)}')
                            if frames:
                                first_frame = frames[0]
                                if isinstance(first_frame, dict):
                                    print(f'  First frame keys: {list(first_frame.keys())}')
                                    # Show sample frame content
                                    if 'objects' in first_frame:
                                        objects = first_frame['objects']
                                        if isinstance(objects, list):
                                            print(f'  Objects in first frame: {len(objects)}')
                                            if objects:
                                                first_obj = objects[0]
                                                print(f'  First object keys: {list(first_obj.keys())}')
                                                print(f'  First object sample: {str(first_obj)[:200]}')
                    
                    # Check for other important fields
                    if 'metadata' in data:
                        print(f'  Has metadata: YES')
                    if 'video' in data:
                        print(f'  Has video field: YES')
                    if 'annotations' in data:
                        print(f'  Has annotations field: YES')
                
        except Exception as e:
            print(f'  ERROR: {e}')
    
    print()
    
    # TASK 6: Inspect structure in detail
    print('TASK 6: DETAILED STRUCTURE ANALYSIS')
    print('-'*80)
    
    # Read one complete sample for full structure
    if samples_to_read:
        sample_path = samples_to_read[0]
        print(f'Full structure analysis for: {sample_path}')
        print()
        
        try:
            with zf.open(sample_path) as f:
                data = json.load(f)
                
                def print_structure(obj, indent=0):
                    prefix = '  ' * indent
                    if isinstance(obj, dict):
                        for key, value in obj.items():
                            if isinstance(value, dict):
                                print(f'{prefix}{key}: dict')
                                print_structure(value, indent + 1)
                            elif isinstance(value, list):
                                print(f'{prefix}{key}: list[{len(value)}]')
                                if value and isinstance(value[0], dict):
                                    print(f'{prefix}  First item structure:')
                                    print_structure(value[0], indent + 2)
                                elif value and len(value) < 5:
                                    print(f'{prefix}  Values: {value}')
                            else:
                                print(f'{prefix}{key}: {type(value).__name__} = {value}')
                    elif isinstance(obj, list):
                        for i, item in enumerate(obj[:3]):  # Show first 3 items
                            print(f'{prefix}[{i}]:')
                            print_structure(item, indent + 1)
                
                print_structure(data)
                
        except Exception as e:
            print(f'ERROR: {e}')
    
    print()
    print('='*80)
    print('AUDIT COMPLETE')
    print('='*80)
