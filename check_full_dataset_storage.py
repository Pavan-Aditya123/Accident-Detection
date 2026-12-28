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
    
    # Estimate storage for full dataset
    # 1,548 train videos + 332 val videos = 1,880 videos
    # Average 5MB per video, ~400 frames per video, ~100KB per frame
    num_videos = 1548 + 332
    estimated_video_storage = num_videos * 5 / 1024  # GB
    estimated_frame_storage = num_videos * 400 * 100 / (1024**2)  # GB
    estimated_label_storage = num_videos * 400 * 1 / (1024**2)  # GB (labels are small)
    total_estimated = estimated_video_storage + estimated_frame_storage + estimated_label_storage
    
    print(f'\nEstimated storage for full YOLO dataset:')
    print(f'  Videos ({num_videos}): {estimated_video_storage:.2f} GB')
    print(f'  Frames: {estimated_frame_storage:.2f} GB')
    print(f'  Labels: {estimated_label_storage:.2f} GB')
    print(f'  Total estimated: {total_estimated:.2f} GB')
    
    if free_gb > total_estimated * 2:  # 2x safety margin
        print(f'\nStatus: SUFFICIENT (Free: {free_gb:.2f} GB, Needed: {total_estimated:.2f} GB)')
    elif free_gb > total_estimated:
        print(f'\nStatus: TIGHT (Free: {free_gb:.2f} GB, Needed: {total_estimated:.2f} GB)')
    else:
        print(f'\nStatus: INSUFFICIENT (Free: {free_gb:.2f} GB, Needed: {total_estimated:.2f} GB)')
        
except Exception as e:
    print(f'Error checking disk space: {e}')
