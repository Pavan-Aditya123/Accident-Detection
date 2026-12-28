"""
Explainable AI Module using Grad-CAM for Accident Detection.
Provides visual explanations and decision reasoning for accident predictions.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import json
from pathlib import Path


@dataclass
class XAIExplanation:
    """Explanation for a single detection."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    grad_cam_heatmap: Optional[np.ndarray] = None
    important_regions: List[Tuple[int, int, int, int]] = None  # List of salient regions
    feature_importance: Dict[str, float] = None
    reasoning: str = ""
    
    def __post_init__(self):
        if self.important_regions is None:
            self.important_regions = []
        if self.feature_importance is None:
            self.feature_importance = {}


@dataclass
class DecisionLog:
    """Log entry for a detection decision."""
    timestamp: str
    frame_number: int
    weather_condition: str
    brightness: float
    contrast: float
    accident_detected: bool
    accident_class: Optional[str]
    confidence: float
    tracking_anomaly: bool
    sudden_stop: bool
    proximity_collision: bool
    trajectory_anomaly: bool
    temporal_confirmed: bool
    severity: Optional[str]
    final_decision: str
    reasoning: str
    bbox: Optional[Tuple[int, int, int, int]] = None


class GradCAMExplainer:
    """
    Grad-CAM implementation for YOLO model explanations.
    Generates heatmaps showing which regions influenced the detection.
    """
    
    def __init__(self, model, target_layer: str = "model.22"):
        """
        Initialize Grad-CAM explainer.
        
        Args:
            model: YOLO model
            target_layer: Layer name for gradient computation
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        target_layer_found = False
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                module.register_forward_hook(forward_hook)
                module.register_backward_hook(backward_hook)
                target_layer_found = True
                break
        
        if not target_layer_found:
            print(f"[Warning] Target layer {self.target_layer} not found, using last conv layer")
            # Fallback to last conv layer
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, torch.nn.Conv2d):
                    module.register_forward_hook(forward_hook)
                    module.register_backward_hook(backward_hook)
                    break
    
    def generate_cam(self, input_tensor: torch.Tensor, 
                    class_idx: Optional[int] = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input tensor (1, 3, H, W)
            class_idx: Target class index (None for max class)
        
        Returns:
            Heatmap as numpy array (H, W)
        """
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling gradients
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)
        
        # Weighted combination of activations
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Resize to input size
        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]), 
                          mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        return cam
    
    def overlay_heatmap(self, image: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.4) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            image: Original BGR image
            heatmap: Grad-CAM heatmap (0-1)
            alpha: Overlay transparency
        
        Returns:
            Image with heatmap overlay
        """
        # Convert heatmap to colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Resize to match image
        heatmap_color = cv2.resize(heatmap_color, (image.shape[1], image.shape[0]))
        
        # Overlay
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
        
        return overlay


class DecisionLogger:
    """
    Logs detection decisions with reasoning for XAI reports.
    """
    
    def __init__(self, output_dir: str = "results/xai_logs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.decision_logs: List[DecisionLog] = []
        self.current_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def log_decision(self, frame_num: int, weather_analysis: Dict,
                    accident_detected: bool, accident_class: Optional[str],
                    confidence: float, tracking_analysis: Dict,
                    temporal_confirmed: bool, severity: Optional[str],
                    final_decision: str, reasoning: str,
                    bbox: Optional[Tuple[int, int, int, int]] = None):
        """
        Log a detection decision.
        
        Args:
            frame_num: Frame number
            weather_analysis: Weather analysis results
            accident_detected: Whether accident was detected
            accident_class: Accident class name
            confidence: Detection confidence
            tracking_analysis: Tracking analysis results
            temporal_confirmed: Whether temporally confirmed
            severity: Severity assessment
            final_decision: Final decision string
            reasoning: Reasoning explanation
            bbox: Bounding box coordinates
        """
        log_entry = DecisionLog(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            frame_number=frame_num,
            weather_condition=weather_analysis.get("condition", "unknown"),
            brightness=weather_analysis.get("brightness", 0.0),
            contrast=weather_analysis.get("contrast", 0.0),
            accident_detected=accident_detected,
            accident_class=accident_class,
            confidence=confidence,
            tracking_anomaly=tracking_analysis.get("collision_detected", False),
            sudden_stop=tracking_analysis.get("sudden_stops", []),
            proximity_collision=tracking_analysis.get("proximity_collisions", []),
            trajectory_anomaly=tracking_analysis.get("trajectory_anomalies", []),
            temporal_confirmed=temporal_confirmed,
            severity=severity,
            final_decision=final_decision,
            reasoning=reasoning,
            bbox=bbox
        )
        
        self.decision_logs.append(log_entry)
    
    def generate_report(self, video_name: str) -> Dict:
        """
        Generate XAI report from decision logs.
        
        Args:
            video_name: Name of the video being analyzed
        
        Returns:
            Dictionary with report data
        """
        if not self.decision_logs:
            return {"error": "No decision logs available"}
        
        # Statistics
        total_frames = len(self.decision_logs)
        accident_frames = sum(1 for log in self.decision_logs if log.accident_detected)
        confirmed_accidents = sum(1 for log in self.decision_logs if log.temporal_confirmed)
        
        # Weather distribution
        weather_counts = {}
        for log in self.decision_logs:
            cond = log.weather_condition
            weather_counts[cond] = weather_counts.get(cond, 0) + 1
        
        # Severity distribution
        severity_counts = {}
        for log in self.decision_logs:
            if log.severity:
                sev = log.severity
                severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
        # Tracking anomaly distribution
        tracking_anomalies = sum(1 for log in self.decision_logs if log.tracking_anomaly)
        
        report = {
            "session_id": self.current_session_id,
            "video_name": video_name,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "statistics": {
                "total_frames": total_frames,
                "accident_detections": accident_frames,
                "confirmed_accidents": confirmed_accidents,
                "tracking_anomalies": tracking_anomalies,
                "accident_rate": accident_frames / total_frames if total_frames > 0 else 0
            },
            "weather_distribution": weather_counts,
            "severity_distribution": severity_counts,
            "decision_logs": [asdict(log) for log in self.decision_logs]
        }
        
        return report
    
    def save_report(self, video_name: str) -> str:
        """
        Save XAI report to JSON file.
        
        Args:
            video_name: Name of the video
        
        Returns:
            Path to saved report
        """
        report = self.generate_report(video_name)
        
        output_path = self.output_dir / f"xai_report_{self.current_session_id}_{video_name}.json"
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"[+] XAI report saved to: {output_path}")
        return str(output_path)
    
    def clear_logs(self):
        """Clear all decision logs."""
        self.decision_logs = []


class XAIReasoningEngine:
    """
    Generates human-readable reasoning for detection decisions.
    """
    
    @staticmethod
    def generate_reasoning(weather_analysis: Dict, 
                         tracking_analysis: Dict,
                         temporal_status: str,
                         accident_class: Optional[str],
                         confidence: float) -> str:
        """
        Generate reasoning explanation.
        
        Args:
            weather_analysis: Weather analysis results
            tracking_analysis: Tracking analysis results
            temporal_status: Temporal verification status
            accident_class: Accident class name
            confidence: Detection confidence
        
        Returns:
            Human-readable reasoning string
        """
        reasoning_parts = []
        
        # Weather condition
        condition = weather_analysis.get("condition", "clear")
        reasoning_parts.append(f"Weather condition: {condition}")
        
        # Detection confidence
        reasoning_parts.append(f"Detection confidence: {confidence:.2f}")
        
        # Accident class
        if accident_class:
            reasoning_parts.append(f"Accident type: {accident_class}")
        
        # Tracking analysis
        if tracking_analysis.get("collision_detected"):
            reasons = []
            if tracking_analysis.get("sudden_stops"):
                reasons.append("sudden vehicle stop detected")
            if tracking_analysis.get("proximity_collisions"):
                reasons.append("vehicle proximity collision detected")
            if tracking_analysis.get("trajectory_anomalies"):
                reasons.append("abnormal trajectory change detected")
            reasoning_parts.append(f"Tracking evidence: {', '.join(reasons)}")
        
        # Temporal verification
        reasoning_parts.append(f"Temporal verification: {temporal_status}")
        
        # Final decision
        if "CONFIRMED" in temporal_status:
            reasoning_parts.append("Decision: Accident confirmed based on multi-frame evidence and tracking anomalies")
        elif "DETECTED" in temporal_status:
            reasoning_parts.append("Decision: Accident detected but requires temporal confirmation")
        else:
            reasoning_parts.append("Decision: No accident detected")
        
        return ". ".join(reasoning_parts) + "."
