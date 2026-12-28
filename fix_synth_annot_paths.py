import zipfile
import os
import csv
import json
import gzip
from io import StringIO, BytesIO
from collections import defaultdict

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('='*80)
print('ACCIDENT SYNTHETIC ANNOTATION PATH INVESTIGATION')
print('='*80)
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    
    # TASK 1: List actual ZIP entries containing .json.gz
    print('TASK 1: ACTUAL ZIP ENTRIES CONTAINING .JSON.GZ')
    print('-'*80)
    
    all_json_gz = [n for n in zf.namelist() if '.json.gz' in n.lower()]
    print(f'Total .json.gz entries: {len(all_json_gz)}')
    print()
    
    print('First 30 exact paths:')
    for path in all_json_gz[:30]:
        print(f'  {path}')
    print()
    
    # Check directory structure
    print('Directory structure analysis:')
    json_gz_dirs = set()
    for path in all_json_gz:
        if '/' in path:
            json_gz_dirs.add('/'.join(path.split('/')[:-1]))
    
    for d in sorted(json_gz_dirs):
        count = len([p for p in all_json_gz if p.startswith(d + '/')])
        print(f'  {d}/: {count} files')
    print()
    
    # TASK 2: Match CSV paths against ZIP entries
    print('TASK 2: CSV PATH MATCHING AGAINST ZIP ENTRIES')
    print('-'*80)
    
    with zf.open('metadata-synthetic.csv') as f:
        content = f.read().decode('utf-8')
        reader = csv.DictReader(StringIO(content))
        synth_rows = list(reader)
        
        print(f'Total CSV records: {len(synth_rows)}')
        print()
        
        # Build a set of actual ZIP paths (normalized)
        actual_zip_paths_lower = set(p.lower() for p in all_json_gz)
        actual_zip_paths_original = set(all_json_gz)
        
        exact_matches = 0
        normalized_matches = 0
        basename_matches = 0
        missing = []
        
        csv_paths = []
        for row in synth_rows:
            csv_path = row.get('annotations_path', '')
            if csv_path:
                csv_paths.append(csv_path)
        
        print(f'CSV annotation paths: {len(csv_paths)}')
        print()
        
        # Check each CSV path
        for csv_path in csv_paths[:50]:  # Check first 50 for diagnosis
            csv_path_lower = csv_path.lower().replace('\\', '/')
            
            # Exact match
            if csv_path in actual_zip_paths_original:
                exact_matches += 1
            # Normalized match
            elif csv_path_lower in actual_zip_paths_lower:
                normalized_matches += 1
            # Basename match (for diagnosis only)
            else:
                basename = csv_path.split('/')[-1].lower()
                matching_by_basename = [p for p in all_json_gz if p.lower().endswith(basename)]
                if matching_by_basename:
                    basename_matches += 1
                    missing.append((csv_path, 'BASENAME_MATCH', matching_by_basename[0]))
                else:
                    missing.append((csv_path, 'NO_MATCH', None))
        
        print(f'Exact matches: {exact_matches}')
        print(f'Normalized matches (case/slash): {normalized_matches}')
        print(f'Basename-only matches: {basename_matches}')
        print(f'Total missing: {len(missing)}')
        print()
        
        if missing:
            print('Sample missing paths:')
            for csv_path, match_type, actual_path in missing[:10]:
                print(f'  CSV: {csv_path}')
                print(f'    Status: {match_type}')
                if actual_path:
                    print(f'    Actual ZIP path: {actual_path}')
                print()
    
    # Now let's find the correct pattern
    print('Finding correct path pattern:')
    print('-'*80)
    
    # Get a sample CSV path
    sample_csv = csv_paths[0] if csv_paths else None
    print(f'Sample CSV path: {sample_csv}')
    
    # Try to find matching ZIP entry
    if sample_csv:
        sample_basename = sample_csv.split('/')[-1]
        print(f'Sample basename: {sample_basename}')
        
        matching = [p for p in all_json_gz if sample_basename in p]
        if matching:
            print(f'Matching ZIP entries: {matching}')
            
            # Determine the pattern
            if matching:
                actual_path = matching[0]
                print(f'\nActual ZIP path: {actual_path}')
                print(f'CSV path: {sample_csv}')
                print(f'\nDifference analysis needed')
    
    print()
    
    # TASK 3: Read representative annotations
    print('TASK 3: READ REPRESENTATIVE ANNOTATIONS')
    print('-'*80)
    
    # Use actual ZIP paths to read annotations
    samples_to_read = all_json_gz[:10] if len(all_json_gz) >= 10 else all_json_gz
    
    for i, annot_path in enumerate(samples_to_read):
        print(f'\nSample {i+1}: {annot_path}')
        
        try:
            with zf.open(annot_path) as f:
                gz_data = gzip.decompress(f.read())
                data = json.loads(gz_data.decode('utf-8'))
                
                print(f'  JSON root type: {type(data).__name__}')
                
                if isinstance(data, dict):
                    print(f'  Top-level keys: {list(data.keys())}')
                    
                    # Check for frames
                    if 'frames' in data:
                        frames = data['frames']
                        if isinstance(frames, list):
                            print(f'  Frames count: {len(frames)}')
                            if frames:
                                first_frame = frames[0]
                                print(f'  First frame type: {type(first_frame).__name__}')
                                if isinstance(first_frame, dict):
                                    print(f'  First frame keys: {list(first_frame.keys())[:15]}')
                    
                    # Check for objects
                    if 'objects' in data:
                        objects = data['objects']
                        if isinstance(objects, list):
                            print(f'  Objects count: {len(objects)}')
                            if objects:
                                first_obj = objects[0]
                                print(f'  First object type: {type(first_obj).__name__}')
                                if isinstance(first_obj, dict):
                                    print(f'  First object keys: {list(first_obj.keys())[:15]}')
                    
                    # Check for annotations
                    if 'annotations' in data:
                        annots = data['annotations']
                        if isinstance(annots, list):
                            print(f'  Annotations count: {len(annots)}')
                    
                    # Show full structure for first sample
                    if i == 0:
                        print(f'\n  Full structure preview:')
                        for key, value in data.items():
                            if isinstance(value, list):
                                print(f'    {key}: list[{len(value)}]')
                                if value and isinstance(value[0], dict):
                                    print(f'      First item keys: {list(value[0].keys())}')
                            elif isinstance(value, dict):
                                print(f'    {key}: dict with keys {list(value.keys())}')
                            else:
                                print(f'    {key}: {value}')
                
        except Exception as e:
            print(f'  ERROR: {e}')
    
    print()
    print('='*80)
    print('INVESTIGATION COMPLETE')
    print('='*80)
