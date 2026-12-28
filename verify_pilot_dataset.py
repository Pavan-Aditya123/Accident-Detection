import os
import cv2
import random

PILOT_OUTPUT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\pilot_yolo_dataset'

print('='*80)
print('PILOT DATASET VERIFICATION')
print('='*80)
print()

# Check train images
train_images_dir = os.path.join(PILOT_OUTPUT_DIR, 'images', 'train')
train_labels_dir = os.path.join(PILOT_OUTPUT_DIR, 'labels', 'train')

train_images = os.listdir(train_images_dir)
print(f'Train images: {len(train_images)}')

train_labels = os.listdir(train_labels_dir)
print(f'Train labels: {len(train_labels)}')

# Check val images
val_images_dir = os.path.join(PILOT_OUTPUT_DIR, 'images', 'val')
val_labels_dir = os.path.join(PILOT_OUTPUT_DIR, 'labels', 'val')

val_images = os.listdir(val_images_dir)
print(f'Val images: {len(val_images)}')

val_labels = os.listdir(val_labels_dir)
print(f'Val labels: {len(val_labels)}')

print()

# Verify random samples
print('Verifying random samples...')
print()

for split in ['train', 'val']:
    images_dir = os.path.join(PILOT_OUTPUT_DIR, 'images', split)
    labels_dir = os.path.join(PILOT_OUTPUT_DIR, 'labels', split)
    
    images = os.listdir(images_dir)
    random.seed(42)
    sample_images = random.sample(images, min(5, len(images)))
    
    print(f'{split.upper()} set samples:')
    for img_name in sample_images:
        img_path = os.path.join(images_dir, img_name)
        label_name = img_name.replace('.jpg', '.txt')
        label_path = os.path.join(labels_dir, label_name)
        
        # Read image
        img = cv2.imread(img_path)
        if img is not None:
            print(f'  {img_name}: {img.shape}')
        else:
            print(f'  {img_name}: ERROR - could not read')
        
        # Read label
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = f.readlines()
            print(f'    Labels: {len(labels)} objects')
            if labels:
                print(f'    First label: {labels[0].strip()}')
        else:
            print(f'    ERROR: label file not found')
    print()

# Check data.yaml
import yaml
data_yaml_path = os.path.join(PILOT_OUTPUT_DIR, 'data.yaml')
with open(data_yaml_path, 'r') as f:
    data_yaml = yaml.safe_load(f)

print('data.yaml contents:')
print(f'  path: {data_yaml["path"]}')
print(f'  train: {data_yaml["train"]}')
print(f'  val: {data_yaml["val"]}')
print(f'  names: {data_yaml["names"]}')
print()

print('='*80)
print('VERIFICATION COMPLETE')
print('='*80)
