import zipfile
import os

zip_path = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'

print('ZIP FILE INSPECTION')
print('=' * 60)
print(f'Filename: archive.zip')
print(f'Path: {zip_path}')
print(f'Size: {os.path.getsize(zip_path):,} bytes ({os.path.getsize(zip_path) / (1024**3):.2f} GB)')
print()

with zipfile.ZipFile(zip_path, 'r') as zf:
    print(f'Total files in archive: {len(zf.namelist())}')
    print(f'Compressed size: {sum(info.file_size for info in zf.filelist):,} bytes')
    print(f'Uncompressed size: {sum(info.file_size for info in zf.filelist):,} bytes ({sum(info.file_size for info in zf.filelist) / (1024**3):.2f} GB)')
    print()
    
    print('TOP-LEVEL DIRECTORY STRUCTURE:')
    print('-' * 60)
    top_dirs = set()
    for name in zf.namelist():
        if '/' in name:
            top_dir = name.split('/')[0]
            top_dirs.add(top_dir)
    for d in sorted(top_dirs):
        print(f'  {d}/')
    print()
    
    print('ALL FILES AND DIRECTORIES (first 100):')
    print('-' * 60)
    for i, name in enumerate(zf.namelist()[:100]):
        is_dir = name.endswith('/')
        size = zf.getinfo(name).file_size if not is_dir else 0
        marker = 'DIR ' if is_dir else 'FILE'
        print(f'  {marker} {size:>12,} bytes  {name}')
    if len(zf.namelist()) > 100:
        print(f'  ... and {len(zf.namelist()) - 100} more files')
