import shutil
import os

# Check disk space for D drive
try:
    usage = shutil.disk_usage('D:\\')
    total_gb = usage.total / (1024**3)
    used_gb = usage.used / (1024**3)
    free_gb = usage.free / (1024**3)
    
    print(f'Drive D: space:')
    print(f'  Total: {total_gb:.2f} GB')
    print(f'  Used: {used_gb:.2f} GB')
    print(f'  Free: {free_gb:.2f} GB')
    
    # Estimate storage for pilot dataset
    # Assume 100 videos, average 5MB per video, ~400 frames per video, ~100KB per frame
    estimated_video_storage = 100 * 5 / 1024  # GB
    estimated_frame_storage = 100 * 400 * 100 / (1024**2)  # GB
    estimated_label_storage = 100 * 400 * 1 / (1024**2)  # GB (labels are small)
    total_estimated = estimated_video_storage + estimated_frame_storage + estimated_label_storage
    
    print(f'\nEstimated storage for pilot dataset:')
    print(f'  Videos: {estimated_video_storage:.2f} GB')
    print(f'  Frames: {estimated_frame_storage:.2f} GB')
    print(f'  Labels: {estimated_label_storage:.2f} GB')
    print(f'  Total estimated: {total_estimated:.2f} GB')
    
    if free_gb > total_estimated * 2:  # 2x safety margin
        print(f'\nStatus: SUFFICIENT (Free: {free_gb:.2f} GB, Needed: {total_estimated:.2f} GB)')
    else:
        print(f'\nStatus: INSUFFICIENT (Free: {free_gb:.2f} GB, Needed: {total_estimated:.2f} GB)')
        
except Exception as e:
    print(f'Error checking disk space: {e}')
