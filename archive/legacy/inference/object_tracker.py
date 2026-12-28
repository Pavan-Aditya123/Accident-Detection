"""
Object Tracking Module using SORT (Simple Online and Realtime Tracking).
Tracks vehicles across frames to detect collision events and reduce false positives.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import deque

@dataclass
class Track:
    """Represents a tracked object (vehicle)."""
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    velocity: Tuple[float, float]  # vx, vy
    history: List[Tuple[float, float, float, float]]  # bbox history
    frame_seen: int
    frames_since_update: int
    
    def __post_init__(self):
        if not self.history:
            self.history = [self.bbox]
    
    def update(self, bbox: Tuple[float, float, float, float], confidence: float, frame_num: int):
        """Update track with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        self.frame_seen = frame_num
        self.frames_since_update = 0
        
        # Calculate velocity
        if len(self.history) > 0:
            prev_bbox = self.history[-1]
            prev_center = ((prev_bbox[0] + prev_bbox[2]) / 2, (prev_bbox[1] + prev_bbox[3]) / 2)
            curr_center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            self.velocity = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
        
        self.history.append(bbox)
        if len(self.history) > 30:  # Keep last 30 frames
            self.history.pop(0)
    
    def increment_age(self):
        """Increment frames since last update."""
        self.frames_since_update += 1


class CollisionDetector:
    """
    Detects collision events based on tracking anomalies.
    Analyzes sudden stops, trajectory changes, and proximity between tracks.
    """
    
    def __init__(self, 
                 stop_threshold: float = 2.0,  # pixels per frame
                 proximity_threshold: float = 50.0,  # pixels
                 velocity_change_threshold: float = 10.0):  # pixels per frame
        self.stop_threshold = stop_threshold
        self.proximity_threshold = proximity_threshold
        self.velocity_change_threshold = velocity_change_threshold
        
        # Track collision events
        self.collision_events: List[Dict] = []
        self.track_velocities: Dict[int, deque] = {}  # track_id -> velocity history
    
    def detect_sudden_stop(self, track: Track) -> bool:
        """Detect if a vehicle suddenly stopped."""
        if len(track.history) < 5:
            return False
        
        # Calculate average velocity over last 5 frames
        recent_velocities = []
        for i in range(len(track.history) - 5, len(track.history)):
            if i > 0:
                prev_bbox = track.history[i-1]
                curr_bbox = track.history[i]
                prev_center = ((prev_bbox[0] + prev_bbox[2]) / 2, (prev_bbox[1] + prev_bbox[3]) / 2)
                curr_center = ((curr_bbox[0] + curr_bbox[2]) / 2, (curr_bbox[1] + curr_bbox[3]) / 2)
                vel = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
                recent_velocities.append(vel)
        
        if len(recent_velocities) < 5:
            return False
        
        avg_velocity = np.mean([np.sqrt(v[0]**2 + v[1]**2) for v in recent_velocities])
        
        # Check if velocity dropped significantly
        if len(track.history) >= 10:
            old_velocities = []
            for i in range(len(track.history) - 10, len(track.history) - 5):
                if i > 0:
                    prev_bbox = track.history[i-1]
                    curr_bbox = track.history[i]
                    prev_center = ((prev_bbox[0] + prev_bbox[2]) / 2, (prev_bbox[1] + prev_bbox[3]) / 2)
                    curr_center = ((curr_bbox[0] + curr_bbox[2]) / 2, (curr_bbox[1] + curr_bbox[3]) / 2)
                    vel = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
                    old_velocities.append(vel)
            
            if old_velocities:
                old_avg_velocity = np.mean([np.sqrt(v[0]**2 + v[1]**2) for v in old_velocities])
                # Sudden stop: velocity dropped by 80% or more
                if old_avg_velocity > self.stop_threshold and avg_velocity < self.stop_threshold * 0.2:
                    return True
        
        return avg_velocity < self.stop_threshold
    
    def detect_proximity_collision(self, tracks: List[Track]) -> List[Tuple[int, int]]:
        """Detect if two tracks are in close proximity (potential collision)."""
        collisions = []
        
        for i, track1 in enumerate(tracks):
            for j, track2 in enumerate(tracks):
                if i >= j:
                    continue
                
                # Calculate centers
                center1 = ((track1.bbox[0] + track1.bbox[2]) / 2, (track1.bbox[1] + track1.bbox[3]) / 2)
                center2 = ((track2.bbox[0] + track2.bbox[2]) / 2, (track2.bbox[1] + track2.bbox[3]) / 2)
                
                # Calculate distance
                distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                
                if distance < self.proximity_threshold:
                    collisions.append((track1.track_id, track2.track_id))
        
        return collisions
    
    def detect_trajectory_anomaly(self, track: Track) -> bool:
        """Detect sudden trajectory changes."""
        if len(track.history) < 10:
            return False
        
        # Calculate direction changes
        directions = []
        for i in range(2, len(track.history)):
            prev_bbox = track.history[i-2]
            curr_bbox = track.history[i-1]
            next_bbox = track.history[i]
            
            prev_center = ((prev_bbox[0] + prev_bbox[2]) / 2, (prev_bbox[1] + prev_bbox[3]) / 2)
            curr_center = ((curr_bbox[0] + curr_bbox[2]) / 2, (curr_bbox[1] + curr_bbox[3]) / 2)
            next_center = ((next_bbox[0] + next_bbox[2]) / 2, (next_bbox[1] + next_bbox[3]) / 2)
            
            vec1 = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
            vec2 = (next_center[0] - curr_center[0], next_center[1] - curr_center[1])
            
            # Calculate angle change
            angle1 = np.arctan2(vec1[1], vec1[0])
            angle2 = np.arctan2(vec2[1], vec2[0])
            angle_change = abs(angle2 - angle1)
            
            if angle_change > np.pi:
                angle_change = 2 * np.pi - angle_change
            
            directions.append(angle_change)
        
        # Check for sharp turn (> 45 degrees)
        if directions:
            max_angle_change = max(directions)
            if max_angle_change > np.pi / 4:  # 45 degrees
                return True
        
        return False
    
    def analyze_tracks(self, tracks: List[Track], frame_num: int) -> Dict:
        """Analyze all tracks for collision indicators."""
        analysis = {
            "frame": frame_num,
            "sudden_stops": [],
            "proximity_collisions": [],
            "trajectory_anomalies": [],
            "collision_detected": False
        }
        
        # Detect sudden stops
        for track in tracks:
            if self.detect_sudden_stop(track):
                analysis["sudden_stops"].append(track.track_id)
        
        # Detect proximity collisions
        proximity_collisions = self.detect_proximity_collision(tracks)
        analysis["proximity_collisions"] = proximity_collisions
        
        # Detect trajectory anomalies
        for track in tracks:
            if self.detect_trajectory_anomaly(track):
                analysis["trajectory_anomalies"].append(track.track_id)
        
        # Overall collision detection
        if (analysis["sudden_stops"] or 
            analysis["proximity_collisions"] or 
            analysis["trajectory_anomalies"]):
            analysis["collision_detected"] = True
        
        return analysis


class SimpleTracker:
    """
    Simplified object tracker using IoU-based association.
    A lightweight alternative to SORT for basic vehicle tracking.
    """
    
    def __init__(self, max_age: int = 30, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.tracks: List[Track] = []
        self.next_track_id = 1
    
    def iou(self, bbox1: Tuple[float, float, float, float], 
            bbox2: Tuple[float, float, float, float]) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections: List[Tuple[str, float, Tuple[float, float, float, float]]], 
               frame_num: int) -> List[Track]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of (class_name, confidence, bbox) tuples
            frame_num: Current frame number
        
        Returns:
            List of active tracks
        """
        # Increment age of existing tracks
        for track in self.tracks:
            track.increment_age()
        
        # Remove old tracks
        self.tracks = [t for t in self.tracks if t.frames_since_update < self.max_age]
        
        # Associate detections with tracks
        matched_tracks = set()
        new_detections = []
        
        for class_name, confidence, bbox in detections:
            best_iou = 0.0
            best_track = None
            
            for track in self.tracks:
                if track.class_name == class_name and track.track_id not in matched_tracks:
                    iou_score = self.iou(track.bbox, bbox)
                    if iou_score > best_iou:
                        best_iou = iou_score
                        best_track = track
            
            if best_track and best_iou >= self.iou_threshold:
                best_track.update(bbox, confidence, frame_num)
                matched_tracks.add(best_track.track_id)
            else:
                new_detections.append((class_name, confidence, bbox))
        
        # Create new tracks for unmatched detections
        for class_name, confidence, bbox in new_detections:
            new_track = Track(
                track_id=self.next_track_id,
                class_name=class_name,
                bbox=bbox,
                confidence=confidence,
                velocity=(0.0, 0.0),
                history=[bbox],
                frame_seen=frame_num,
                frames_since_update=0
            )
            self.tracks.append(new_track)
            self.next_track_id += 1
        
        return self.tracks
    
    def get_active_tracks(self) -> List[Track]:
        """Return all active tracks."""
        return [t for t in self.tracks if t.frames_since_update < 5]
