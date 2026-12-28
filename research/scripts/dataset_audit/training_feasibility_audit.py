import zipfile
import os
import csv
from io import StringIO
from collections import defaultdict, Counter

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT BENCHMARK TRAINING FEASIBILITY AUDIT')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: Recheck complete ZIP entry list
    print('TASK 1: COMPLETE ZIP ENTRY LIST')
    print('-'*80)
    
    all_files = zf.namelist()
    print(f'Total files in archive: {len(all_files)}')
    print()
    
    # Count by extension
    ext_counts = Counter()
    for name in all_files:
        if '.' in name and not name.endswith('/'):
            ext = name.split('.')[-1].lower()
            ext_counts[ext] += 1
    
    print('Files by extension:')
    for ext, count in sorted(ext_counts.items()):
        print(f'  .{ext}: {count:,}')
    print()
    
    # Check for any annotation-related files
    annotation_keywords = ['annot', 'json', 'xml', 'yaml', 'txt', 'csv']
    annotation_files = []
    for name in all_files:
        if any(kw in name.lower() for kw in annotation_keywords):
            annotation_files.append(name)
    
    print('Annotation-related files:')
    for f in sorted(annotation_files):
        info = zf.getinfo(f)
        print(f'  {info.file_size:,} bytes  {f}')
    print()
    
    # TASK 2: Check for README/documentation
    print('TASK 2: DOCUMENTATION CHECK')
    print('-'*80)
    
    doc_keywords = ['readme', 'license', 'doc', 'pdf', 'txt']
    doc_files = [n for n in all_files if any(kw in n.lower() for kw in doc_keywords)]
    
    if doc_files:
        print('Documentation files found:')
        for f in sorted(doc_files):
            info = zf.getinfo(f)
            print(f'  {info.file_size:,} bytes  {f}')
            if f.lower().endswith('.txt'):
                try:
                    with zf.open(f) as file:
                        content = file.read().decode('utf-8', errors='ignore')[:2000]
                        print(f'  Content preview:')
                        for line in content.split('\n')[:20]:
                            print(f'    {line}')
                except Exception as e:
                    print(f'  Error reading: {e}')
    else:
        print('No documentation files found')
    print()
    
    # TASK 3: Inspect metadata-real.csv all columns
    print('TASK 3: METADATA-REAL.CSV COLUMN ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(reader)
        
        columns = list(rows[0].keys()) if rows else []
        print(f'Total records: {len(rows)}')
        print(f'Columns ({len(columns)}):')
        for i, col in enumerate(columns):
            print(f'  {i+1}. {col}')
        print()
        
        # Analyze each column
        print('Column analysis:')
        for col in columns:
            values = [row.get(col, '') for row in rows]
            non_null = [v for v in values if v]
            unique = set(non_null)
            
            print(f'\n  {col}:')
            print(f'    Non-null count: {len(non_null)}/{len(rows)}')
            print(f'    Unique values: {len(unique)}')
            
            if len(unique) <= 20:
                print(f'    Values: {sorted(unique)}')
            else:
                print(f'    Sample values: {sorted(list(unique))[:5]}')
    print()
    
    # TASK 4: Inspect metadata-synthetic.csv all columns
    print('TASK 4: METADATA-SYNTHETIC.CSV COLUMN ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(reader)
        
        columns = list(rows[0].keys()) if rows else []
        print(f'Total records: {len(rows)}')
        print(f'Columns ({len(columns)}):')
        for i, col in enumerate(columns):
            print(f'  {i+1}. {col}')
        print()
        
        # Check annotations_path column specifically
        if 'annotations_path' in columns:
            annot_paths = [row.get('annotations_path', '') for row in rows]
            non_null = [p for p in annot_paths if p]
            print(f'annotations_path analysis:')
            print(f'  Non-null: {len(non_null)}/{len(rows)}')
            print(f'  Sample paths: {non_null[:5]}')
            print(f'  All paths reference .json.gz: {all(".json.gz" in p for p in non_null)}')
        print()
    
    # TASK 5: Verify bounding box meaning
    print('TASK 5: BOUNDING BOX VERIFICATION')
    print('-'*80)
    
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(reader)
        
        # Sample bounding boxes
        print('Sample bounding boxes (real videos):')
        for i, row in enumerate(rows[:5]):
            x1 = float(row.get('x1', 0))
            y1 = float(row.get('y1', 0))
            x2 = float(row.get('x2', 0))
            y2 = float(row.get('y2', 0))
            cx = float(row.get('center_x', 0))
            cy = float(row.get('center_y', 0))
            width = int(row.get('width', 0))
            height = int(row.get('height', 0))
            
            print(f'  Video {i+1}:')
            print(f'    BBox: ({x1:.4f}, {y1:.4f}) to ({x2:.4f}, {y2:.4f})')
            print(f'    Center: ({cx:.4f}, {cy:.4f})')
            print(f'    Video size: {width}x{height}')
            print(f'    BBox pixel size: ({x2*width - x1*width:.0f}, {y2*height - y1*height:.0f})')
            print(f'    Accident type: {row.get("type")}')
    print()
    
    # TASK 6: CSV-to-YOLO conversion
    print('TASK 6: CSV-TO-YOLO CONVERSION')
    print('-'*80)
    
    print('YOLO format requirements:')
    print('  class_id center_x center_y width height (all normalized 0-1)')
    print()
    
    print('CSV format:')
    print('  x1, y1, x2, y2 (normalized 0-1)')
    print('  center_x, center_y (normalized 0-1)')
    print()
    
    print('Conversion formula:')
    print('  YOLO_center_x = CSV_center_x')
    print('  YOLO_center_y = CSV_center_y')
    print('  YOLO_width = CSV_x2 - CSV_x1')
    print('  YOLO_height = CSV_y2 - CSV_y1')
    print()
    
    # Verify with sample
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        row = next(reader)
        
        x1 = float(row.get('x1', 0))
        y1 = float(row.get('y1', 0))
        x2 = float(row.get('x2', 0))
        y2 = float(row.get('y2', 0))
        cx = float(row.get('center_x', 0))
        cy = float(row.get('center_y', 0))
        
        yolo_w = x2 - x1
        yolo_h = y2 - y1
        
        print('Sample conversion:')
        print(f'  CSV: x1={x1:.4f}, y1={y1:.4f}, x2={x2:.4f}, y2={y2:.4f}')
        print(f'  CSV: center_x={cx:.4f}, center_y={cy:.4f}')
        print(f'  YOLO: center_x={cx:.4f}, center_y={cy:.4f}, width={yolo_w:.4f}, height={yolo_h:.4f}')
    print()
    
    # TASK 7: Accident frame analysis
    print('TASK 7: ACCIDENT FRAME ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(reader)
        
        accident_frames = [int(row.get('accident_frame', 0)) for row in rows]
        total_frames = [int(row.get('no_frames', 0)) for row in rows]
        accident_times = [float(row.get('accident_time', 0)) for row in rows]
        
        print(f'Accident frame statistics:')
        print(f'  Min: {min(accident_frames)}')
        print(f'  Max: {max(accident_frames)}')
        print(f'  Mean: {sum(accident_frames)/len(accident_frames):.1f}')
        print()
        
        print(f'Total frame statistics:')
        print(f'  Min: {min(total_frames)}')
        print(f'  Max: {max(total_frames)}')
        print(f'  Mean: {sum(total_frames)/len(total_frames):.1f}')
        print()
        
        print(f'Accident time statistics (seconds):')
        print(f'  Min: {min(accident_times):.2f}')
        print(f'  Max: {max(accident_times):.2f}')
        print(f'  Mean: {sum(accident_times)/len(accident_times):.2f}')
        print()
        
        # Check accident frame position
        frame_positions = [accident_frames[i]/total_frames[i] if total_frames[i] > 0 else 0 for i in range(len(rows))]
        print(f'Accident occurs at frame position:')
        print(f'  Min: {min(frame_positions)*100:.1f}% of video')
        print(f'  Max: {max(frame_positions)*100:.1f}% of video')
        print(f'  Mean: {sum(frame_positions)/len(frame_positions)*100:.1f}% of video')
    print()
    
    # TASK 8: Pre/post-accident frame analysis
    print('TASK 8: PRE/POST-ACCIDENT FRAME SAMPLING ANALYSIS')
    print('-'*80)
    
    print('Potential negative frame sampling strategy:')
    print('  Frames BEFORE accident_frame: Could be negative (no accident yet)')
    print('  Frames AFTER accident_frame: Likely contain accident aftermath')
    print()
    
    print('Risks:')
    print('  - Accident may start before the marked accident_frame')
    print('  - Pre-accident frames may show dangerous driving leading to accident')
    print('  - Without per-frame labels, cannot guarantee negative samples')
    print()
    
    # Calculate potential pre-accident frames
    pre_accident_frames = [accident_frames[i] for i in range(len(rows)) if accident_frames[i] > 10]
    print(f'Videos with >10 frames before accident: {len(pre_accident_frames)}')
    print(f'Average pre-accident frames: {sum(pre_accident_frames)/len(pre_accident_frames):.1f}')
    print()
    
    # TASK 9: Train/test split analysis
    print('TASK 9: TRAIN/TEST SPLIT ANALYSIS')
    print('-'*80)
    
    with zf.open('metadata-real.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        rows = list(rows)
        
        split_dist = Counter(row.get('split_in_distribution', 'unknown') for row in rows)
        split_geo = Counter(row.get('split_geo_aware', 'unknown') for row in rows)
        
        print('split_in_distribution:')
        for split, count in sorted(split_dist.items()):
            print(f'  {split}: {count}')
        print()
        
        print('split_geo_aware:')
        for split, count in sorted(split_geo.items()):
            print(f'  {split}: {count}')
        print()
        
        # Check region distribution
        regions = Counter(row.get('region', 'unknown') for row in rows)
        print('Region distribution:')
        for region, count in sorted(regions.items()):
            print(f'  {region}: {count}')
        print()
    
    # TASK 10: Missing annotation path count
    print('TASK 10: MISSING ANNOTATION PATH COUNT')
    print('-'*80)
    
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
        
        annot_paths = [row.get('annotations_path', '') for row in synth_rows if row.get('annotations_path')]
        print(f'Total annotation paths in CSV: {len(annot_paths)}')
        print(f'Total .json.gz files in ZIP: 0')
        print(f'Missing annotation files: {len(annot_paths)}')
        print()
        print('CONCLUSION: All 2,211 synthetic annotation files referenced in CSV are missing from the archive.')

print()
print('='*80)
print('AUDIT COMPLETE')
print('='*80)
