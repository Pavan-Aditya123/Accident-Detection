import zipfile
import os
import json
from collections import defaultdict

base = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act'
annot_zip = os.path.join(base, 'annotations.zip')

print('='*80)
print('TU-DAT DEEP ANNOTATION AUDIT')
print('='*80)
print()

# 1. Impact detection count discrepancy
print('ISSUE 1: IMPACT DETECTION COUNT DISCREPANCY')
print('-'*80)
with zipfile.ZipFile(annot_zip, 'r') as zf:
    with zf.open('annotations/all_annotations.json') as f:
        data = json.load(f)
        annotations = data['annotations']
        
        print(f'Total annotation records: {len(annotations)}')
        print()
        
        # Count impact detection with proper handling
        impact_true = 0
        impact_false = 0
        impact_null = 0
        impact_missing = 0
        impact_other = 0
        
        for i, ann in enumerate(annotations):
            impact_det = ann.get('impact_detection')
            if impact_det is None:
                impact_missing += 1
            elif isinstance(impact_det, dict):
                detected = impact_det.get('impact_detected')
                if detected is True:
                    impact_true += 1
                elif detected is False:
                    impact_false += 1
                elif detected is None:
                    impact_null += 1
                else:
                    impact_other += 1
            else:
                impact_other += 1
        
        print(f'Impact detection TRUE: {impact_true}')
        print(f'Impact detection FALSE: {impact_false}')
        print(f'Impact detection NULL: {impact_null}')
        print(f'Impact detection MISSING (key absent): {impact_missing}')
        print(f'Impact detection OTHER (non-bool/non-dict): {impact_other}')
        print(f'Total: {impact_true + impact_false + impact_null + impact_missing + impact_other}')
        print()
        
        # Show sample impact_detection structures
        print('Sample impact_detection structures:')
        for i, ann in enumerate(annotations[:5]):
            print(f'  Record {i}: {ann.get("impact_detection")}')
print()

# 2. Annotation duplication and consistency
print('ISSUE 2: ANNOTATION DUPLICATION AND CONSISTENCY')
print('-'*80)
with zipfile.ZipFile(annot_zip, 'r') as zf:
    # List all files in annotations.zip
    all_files = zf.namelist()
    print(f'Files in annotations.zip: {len(all_files)}')
    for f in sorted(all_files):
        print(f'  {f}')
    print()
    
    # Check individual category JSON files
    category_files = [f for f in all_files if f.endswith('.json') and f != 'annotations/all_annotations.json']
    print(f'Individual category JSON files: {len(category_files)}')
    
    if category_files:
        print('\nReading individual category files:')
        category_data = {}
        for cat_file in category_files:
            try:
                with zf.open(cat_file) as f:
                    cat_data = json.load(f)
                    category_data[cat_file] = cat_data
                    if isinstance(cat_data, list):
                        print(f'  {cat_file}: list with {len(cat_data)} records')
                    elif isinstance(cat_data, dict):
                        print(f'  {cat_file}: dict with keys {list(cat_data.keys())}')
            except Exception as e:
                print(f'  {cat_file}: ERROR - {e}')
        
        # Compare with master annotations
        print('\nComparing with master annotations/all_annotations.json:')
        with zf.open('annotations/all_annotations.json') as f:
            master_data = json.load(f)
            master_annotations = master_data['annotations']
            print(f'  Master annotations count: {len(master_annotations)}')
            
            # Check for duplicate video names across categories
            video_names = defaultdict(list)
            for ann in master_annotations:
                vname = ann.get('video_name', 'unknown')
                label = ann.get('label', 'unknown')
                video_names[vname].append(label)
            
            duplicates = {vname: labels for vname, labels in video_names.items() if len(labels) > 1}
            print(f'\n  Video names appearing in multiple categories: {len(duplicates)}')
            for vname, labels in sorted(duplicates.items())[:10]:
                print(f'    {vname}: {labels}')
print()

# 3. Meaning of labels - inspect annotation metadata
print('ISSUE 3: MEANING OF LABELS')
print('-'*80)
with zipfile.ZipFile(annot_zip, 'r') as zf:
    with zf.open('annotations/all_annotations.json') as f:
        data = json.load(f)
        annotations = data['annotations']
        
        # Group by label
        by_label = defaultdict(list)
        for ann in annotations:
            by_label[ann.get('label', 'unknown')].append(ann)
        
        print('Records by label:')
        for label, anns in sorted(by_label.items()):
            print(f'  {label}: {len(anns)}')
        print()
        
        # Inspect event types per label
        print('Event types by label:')
        for label, anns in sorted(by_label.items()):
            event_types = defaultdict(int)
            for ann in anns:
                for event in ann.get('events', []):
                    event_types[event.get('type', 'unknown')] += 1
            print(f'\n  {label}:')
            for etype, count in sorted(event_types.items()):
                print(f'    {etype}: {count}')
        print()
        
        # Inspect impact detection per label
        print('Impact detection by label:')
        for label, anns in sorted(by_label.items()):
            true_count = sum(1 for ann in anns if ann.get('impact_detection', {}).get('impact_detected') == True)
            false_count = sum(1 for ann in anns if ann.get('impact_detection', {}).get('impact_detected') == False)
            print(f'  {label}: TRUE={true_count}, FALSE={false_count}')
        print()
        
        # Show sample annotation from each label
        print('Sample annotation structure per label:')
        for label, anns in sorted(by_label.items()):
            if anns:
                sample = anns[0]
                print(f'\n  {label}:')
                print(f'    video_name: {sample.get("video_name")}')
                print(f'    video_path: {sample.get("video_path")}')
                print(f'    events: {len(sample.get("events", []))} events')
                if sample.get('events'):
                    for event in sample.get('events', [])[:3]:
                        print(f'      - type: {event.get("type")}, frame: {event.get("frame")}')
                print(f'    impact_detected: {sample.get("impact_detection", {}).get("impact_detected")}')
                print(f'    bounding_boxes_sample: {len(sample.get("bounding_boxes_sample", []))} boxes')
print()

# 4. Cross-reference with actual videos
print('ISSUE 4: VIDEO-TO-ANNOTATION CROSS-REFERENCE')
print('-'*80)
tudat_zip = os.path.join(base, 'TU-DAT-20261226T121938Z-1-001.zip')

with zipfile.ZipFile(tudat_zip, 'r') as vz:
    actual_videos = set()
    for name in vz.namelist():
        if name.endswith(('.mp4', '.mov')):
            actual_videos.add(name.replace('\\', '/').lower())
    
    print(f'Actual videos in TU-DAT ZIP: {len(actual_videos)}')

with zipfile.ZipFile(annot_zip, 'r') as az:
    with az.open('annotations/all_annotations.json') as f:
        data = json.load(f)
        annotations = data['annotations']
        
        matched_by_label = defaultdict(int)
        missing_by_label = defaultdict(list)
        
        for ann in annotations:
            original_path = ann.get('video_path', '').replace('\\', '/')
            relative = 'TU-DAT/' + original_path.split('/TU-DAT/')[-1] if '/TU-DAT/' in original_path else None
            label = ann.get('label', 'unknown')
            vname = ann.get('video_name', 'unknown')
            
            if relative and relative.lower() in actual_videos:
                matched_by_label[label] += 1
            else:
                missing_by_label[label].append(vname)
        
        print('\nMatched by label:')
        for label in sorted(set(matched_by_label) | set(missing_by_label)):
            print(f'  {label}: matched={matched_by_label.get(label, 0)}, missing={len(missing_by_label.get(label, []))}')
        
        print('\nMissing videos by label:')
        for label, names in sorted(missing_by_label.items()):
            print(f'\n  {label} ({len(names)} missing):')
            print(f'    {", ".join(names[:10])}')
            if len(names) > 10:
                print(f'    ... and {len(names) - 10} more')
print()

print('='*80)
print('AUDIT COMPLETE')
print('='*80)
