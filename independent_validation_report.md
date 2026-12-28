# Independent Validation Report: full_yolo_dataset

- Validator: validate_full_yolo_dataset.py (read-only)
- Dataset directory: D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\full_yolo_dataset
- Splits checked: train, val
- Source ZIP, reserved test split, and all dataset files were not opened for writing, moving, renaming, deleting, or regeneration.
- Elapsed time: 1825.7 s
- Overall result: **PASS** (24 checks passed, 0 failed)

## Split inventory

| Split | Images | Labels | Empty labels | Unreadable images |
|---|---|---|---|---|
| train | 55687 | 55687 | 0 | 0 |
| val | 11716 | 11716 | 0 | 0 |

## Per-class object counts

| Class | Independent count | audit_report.md | Result |
|---|---|---|---|
| 0 (Car) | 723167 | 723167 | MATCH |
| 1 (Truck) | 183693 | 183693 | MATCH |
| 2 (Bus) | 26289 | 26289 | MATCH |
| 3 (Motorcycle) | 36999 | 36999 | MATCH |
| 4 (Van) | 0 | 0 | MATCH |

Total objects counted independently: 970148
Total objects recorded in audit_report.md: 970148

## Check results

- **PASS** [TRAIN] JPG image readability (PIL verify + decode)
    - 55687 images opened and fully decoded
- **PASS** [TRAIN] image/label filename pairing
    - 55687 images, 55687 labels; 0 images without labels, 0 labels without images
- **PASS** [TRAIN] missing labels
    - 0 images have no matching TXT label
- **PASS** [TRAIN] missing images
    - 0 labels have no matching JPG image
- **PASS** [TRAIN] duplicate image filenames
    - 0 duplicates found while scanning
- **PASS** [TRAIN] duplicate label filenames
    - 0 duplicates found while scanning
- **PASS** [TRAIN] YOLO label format (5 fields, class 0-4, finite normalized boxes, w/h > 0)
    - 0 violating lines/files
- **PASS** [TRAIN] stray files in split directories
    - unexpected non-JPG/non-TXT entries reported if present
- **PASS** [TRAIN] split size matches stated count
    - found 55687 images, stated 55687
- **PASS** [TRAIN] filename-stem pairing sanity (stem-set comparison both directions)
    - 55687 stems shared by the image and label directories; 55687 images; 55687 labels
- **PASS** [TRAIN] empty label files (negative samples)
    - 0 empty label files (informational; empty labels are valid)
- **PASS** [VAL] JPG image readability (PIL verify + decode)
    - 11716 images opened and fully decoded
- **PASS** [VAL] image/label filename pairing
    - 11716 images, 11716 labels; 0 images without labels, 0 labels without images
- **PASS** [VAL] missing labels
    - 0 images have no matching TXT label
- **PASS** [VAL] missing images
    - 0 labels have no matching JPG image
- **PASS** [VAL] duplicate image filenames
    - 0 duplicates found while scanning
- **PASS** [VAL] duplicate label filenames
    - 0 duplicates found while scanning
- **PASS** [VAL] YOLO label format (5 fields, class 0-4, finite normalized boxes, w/h > 0)
    - 0 violating lines/files
- **PASS** [VAL] stray files in split directories
    - unexpected non-JPG/non-TXT entries reported if present
- **PASS** [VAL] split size matches stated count
    - found 11716 images, stated 11716
- **PASS** [VAL] filename-stem pairing sanity (stem-set comparison both directions)
    - 11716 stems shared by the image and label directories; 11716 images; 11716 labels
- **PASS** [VAL] empty label files (negative samples)
    - 0 empty label files (informational; empty labels are valid)
- **PASS** [CROSS] duplicate basenames across train and val
    - 0 basenames appear in both splits
- **PASS** [CLASSES] per-class object counts vs audit_report.md
    - class 0 (Car): 723167 objects [audit: 723167, MATCH]
    - class 1 (Truck): 183693 objects [audit: 183693, MATCH]
    - class 2 (Bus): 26289 objects [audit: 26289, MATCH]
    - class 3 (Motorcycle): 36999 objects [audit: 36999, MATCH]
    - class 4 (Van): 0 objects [audit: 0, MATCH]

## Notes

- Empty label files are valid YOLO negative samples; they are reported as an informational count, not a failure.
- Image readability uses Pillow `verify()` followed by a full `load()` decode, which also detects truncated files.
- Class-count comparison is against the numbers embedded in this validator (sourced from audit_report.md): Car=723167, Truck=183693, Bus=26289, Motorcycle=36999, Van=0.
