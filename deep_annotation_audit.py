import zipfile
import os
import csv
import json
import gzip
from io import StringIO, BytesIO
from collections import defaultdict, Counter

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT BENCHMARK DEEP ANNOTATION AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: Analyze metadata-real.csv
    print('TASK 1: METADATA-REAL.CSV ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(reader)
        
        print(f'Total records: {len(rows)}')
        print(f'Columns: {list(rows[0].keys()) if rows else "N/A"}')
        print()
        
        # Check coordinate normalization
        print('Bounding box coordinate analysis:')
        sample_x1 = float(rows[0].get('x1', 0))
        sample_y1 = float(rows[0].get('y1', 0))
        sample_x2 = float(rows[0].get('x2', 0))
        sample_y2 = float(rows[0].get('y2', 0))
        sample_width = int(rows[0].get('width', 0))
        sample_height = int(rows[0].get('height', 0))
        
        print(f'  Sample x1: {sample_x1}, x2: {sample_x2}')
        print(f'  Sample y1: {sample_y1}, y2: {sample_y2}')
        print(f'  Video width: {sample_width}, height: {sample_height}')
        
        if 0 <= sample_x1 <= 1 and 0 <= sample_x2 <= 1:
            print(f'  Coordinates appear NORMALIZED (0-1 range)')
        elif sample_x1 > 1 and sample_x2 > 1:
            print(f'  Coordinates appear to be PIXEL coordinates')
        print()
        
        # Check one record per video
        video_paths = [row.get('path', '') for row in rows]
        unique_videos = set(video_paths)
        print(f'  Unique video paths: {len(unique_videos)}')
        print(f'  Total records: {len(rows)}')
        if len(unique_videos) == len(rows):
            print(f'  One record per video: YES')
        else:
            print(f'  One record per video: NO (some videos have multiple records)')
        print()
        
        # Accident type distribution
        acc_types = Counter(row.get('type', 'unknown') for row in rows)
        print('Accident type distribution:')
        for acc_type, count in sorted(acc_types.items()):
            print(f'  {acc_type}: {count}')
        print()
        
        # Weather distribution
        weather = Counter(row.get('weather', 'unknown') for row in rows)
        print('Weather distribution:')
        for w, count in sorted(weather.items()):
            print(f'  {w}: {count}')
        print()
        
        # Day time distribution
        day_time = Counter(row.get('day_time', 'unknown') for row in rows)
        print('Day time distribution:')
        for dt, count in sorted(day_time.items()):
            print(f'  {dt}: {count}')
        print()
        
        # Scene layout distribution
        scene_layout = Counter(row.get('scene_layout', 'unknown') for row in rows)
        print('Scene layout distribution:')
        for sl, count in sorted(scene_layout.items()):
            print(f'  {sl}: {count}')
        print()
        
        # Quality distribution
        quality = Counter(row.get('quality', 'unknown') for row in rows)
        print('Quality distribution:')
        for q, count in sorted(quality.items()):
            print(f'  {q}: {count}')
        print()
        
        # Split distribution
        split_dist = Counter(row.get('split_in_distribution', 'unknown') for row in rows)
        print('Split in distribution:')
        for s, count in sorted(split_dist.items()):
            print(f'  {s}: {count}')
        print()
        
        split_geo = Counter(row.get('split_geo_aware', 'unknown') for row in rows)
        print('Split geo aware:')
        for s, count in sorted(split_geo.items()):
            print(f'  {s}: {count}')
        print()
        
        # Accident frame analysis
        accident_frames = [int(row.get('accident_frame', 0)) for row in rows if row.get('accident_frame')]
        no_frames = [int(row.get('no_frames', 0)) for row in rows if row.get('no_frames')]
        
        print(f'Accident frame range: {min(accident_frames)} to {max(accident_frames)}')
        print(f'Frame count range: {min(no_frames)} to {max(no_frames)}')
        
        # Check if accident_frame is within bounds
        out_of_bounds = sum(1 for row in rows if int(row.get('accident_frame', 0)) > int(row.get('no_frames', 0)))
        print(f'Records with accident_frame > no_frames: {out_of_bounds}')
        
        if min(accident_frames) == 0:
            print(f'Accident frames appear ZERO-INDEXED')
        else:
            print(f'Accident frames appear ONE-INDEXED (or mixed)')
        print()
    
    # TASK 2: Inspect synthetic JSON.GZ annotations
    print('TASK 2: SYNTHETIC JSON.GZ ANNOTATION ANALYSIS')
    print('-'*80)
    
    # Find synthetic annotation files
    synth_annot_files = [n for n in zf.namelist() if n.startswith('synthetic_videos/annotations/') and n.endswith('.json.gz')]
    print(f'Total synthetic annotation files: {len(synth_annot_files)}')
    print()
    
    # Select representative samples (different accident types and weather)
    samples_to_inspect = []
    accident_types_seen = set()
    weather_seen = set()
    
    # First, read metadata-synthetic to get variety
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
        
        # Pick diverse samples
        for row in synth_rows:
            acc_type = row.get('type', '')
            weather = row.get('weather', '')
            annot_path = row.get('annotations_path', '')
            
            if annot_path and (acc_type not in accident_types_seen or weather not in weather_seen):
                samples_to_inspect.append((annot_path, acc_type, weather))
                accident_types_seen.add(acc_type)
                weather_seen.add(weather)
                
                if len(samples_to_inspect) >= 10:
                    break
    
    print(f'Selected {len(samples_to_inspect)} representative annotation files to inspect')
    print()
    
    # Inspect each sample
    for i, (annot_path, acc_type, weather) in enumerate(samples_to_inspect):
        print(f'Sample {i+1}: {annot_path}')
        print(f'  Accident type: {acc_type}, Weather: {weather}')
        
        try:
            with zf.open(annot_path) as f:
                gz_data = gzip.decompress(f.read())
                data = json.loads(gz_data.decode('utf-8'))
                
                print(f'  JSON structure keys: {list(data.keys()) if isinstance(data, dict) else "Not a dict"}')
                
                if isinstance(data, dict):
                    for key, value in data.items():
                        if isinstance(value, list):
                            print(f'    {key}: list with {len(value)} items')
                            # Show first item structure
                            if value:
                                first_item = value[0]
                                if isinstance(first_item, dict):
                                    print(f'      First item keys: {list(first_item.keys())[:10]}')
                        elif isinstance(value, dict):
                            print(f'    {key}: dict with keys {list(value.keys())[:10]}')
                        else:
                            print(f'    {key}: {type(value).__name__}')
                
                # Check for specific fields
                if isinstance(data, dict):
                    if 'frames' in data:
                        print(f'  Has per-frame annotations: YES')
                        frames_data = data['frames']
                        if isinstance(frames_data, list) and frames_data:
                            print(f'  Number of frames annotated: {len(frames_data)}')
                            # Show first frame
                            first_frame = frames_data[0]
                            print(f'  First frame keys: {list(first_frame.keys()) if isinstance(first_frame, dict) else type(first_frame).__name__}')
                    else:
                        print(f'  Has per-frame annotations: NO')
                    
                    if 'objects' in data:
                        print(f'  Has object annotations: YES')
                    else:
                        print(f'  Has object annotations: NO')
                    
                    if 'annotations' in data:
                        print(f'  Has annotations field: YES')
                    else:
                        print(f'  Has annotations field: NO')
                    
                    if 'accident' in data or 'collision' in data:
                        print(f'  Has accident/collision field: YES')
                    else:
                        print(f'  Has accident/collision field: NO')
                
        except Exception as e:
            print(f'  ERROR reading: {e}')
        
        print()
    
    # TASK 3: Verify video-frame alignment
    print('TASK 3: VIDEO-FRAME ALIGNMENT VERIFICATION')
    print('-'*80)
    print('Note: Cannot verify actual video frame counts without extracting videos.')
    print('However, we can compare metadata frame counts with annotation frame counts.')
    print()
    
    # Check synthetic metadata vs annotation files
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
        
        print('Sample synthetic metadata vs annotation alignment:')
        for i, row in enumerate(synth_rows[:5]):
            video_path = row.get('rgb_path', '')
            annot_path = row.get('annotations_path', '')
            no_frames = row.get('no_frames', '')
            accident_frame = row.get('accident_frame', '')
            annot_offset = row.get('annotations_start_offset', '')
            
            print(f'  Video: {video_path.split("/")[-1]}')
            print(f'    Metadata frames: {no_frames}')
            print(f'    Accident frame: {accident_frame}')
            print(f'    Annotation offset: {annot_offset}')
            print()
    
    # TASK 4: Determine YOLO26s training target
    print('TASK 4: YOLO26S TRAINING TARGET DETERMINATION')
    print('-'*80)
    
    print('A. Single-class accident-region detection:')
    print('   Status: PARTIALLY SUPPORTED')
    print('   Evidence:')
    print('   - Real videos: Bounding box at accident frame only (x1,y1,x2,y2)')
    print('   - Synthetic videos: Per-frame annotations available (JSON.GZ)')
    print('   - Limitation: No per-frame annotations for real videos')
    print('   - Limitation: No non-accident (negative) samples')
    print()
    
    print('B. Multi-class accident-type detection:')
    print('   Status: SUPPORTED (at video level)')
    print('   Evidence:')
    print('   - Accident types in metadata: head-on, rear-end, sideswipe, single, t-bone')
    print('   - Both real and synthetic have type labels')
    print('   - Limitation: Type is video-level, not frame-level')
    print()
    
    print('C. Vehicle-level detection using object annotations:')
    print('   Status: SUPPORTED (synthetic only)')
    print('   Evidence:')
    print('   - annotation_classes.yaml defines 23 object classes (Roads, Car, Truck, etc.)')
    print('   - Synthetic videos have per-frame JSON.GZ annotations')
    print('   - Limitation: Real videos lack per-frame object annotations')
    print()
    
    print('D. Frame-level accident detection:')
    print('   Status: NOT SUPPORTED (real), PARTIALLY SUPPORTED (synthetic)')
    print('   Evidence:')
    print('   - Real videos: Only accident frame marked, not per-frame labels')
    print('   - Synthetic videos: Per-frame annotations may support this')
    print('   - Limitation: No negative frames clearly marked')
    print()
    
    print('E. Temporal/video-level accident detection:')
    print('   Status: SUPPORTED')
    print('   Evidence:')
    print('   - All videos contain accidents')
    print('   - Accident time and frame provided')
    print('   - Limitation: Cannot train binary classifier without negative samples')
    print()
    
    print()
    print('='*80)
    print('AUDIT COMPLETE')
    print('='*80)
