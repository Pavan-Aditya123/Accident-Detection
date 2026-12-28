"""
Weather Condition Detection Module.
Detects weather conditions (clear, rain, fog, snow) from video frames
and provides adaptive confidence thresholds for accident detection.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
from enum import Enum


class WeatherCondition(Enum):
    """Weather condition types."""
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    SNOW = "snow"
    NIGHT = "night"
    LOW_LIGHT = "low_light"


@dataclass
class WeatherAnalysis:
    """Weather analysis result."""
    condition: WeatherCondition
    confidence: float
    brightness: float
    contrast: float
    blur_score: float
    rain_intensity: float
    fog_density: float
    recommended_confidence_threshold: float


class WeatherDetector:
    """
    Detects weather conditions from video frames using image analysis.
    Provides adaptive confidence thresholds based on conditions.
    """
    
    def __init__(self):
        # Thresholds for different conditions
        self.brightness_threshold = 100.0  # Below this is considered low light
        self.rain_threshold = 0.15  # Rain detection threshold
        self.fog_threshold = 0.3  # Fog detection threshold
        self.blur_threshold = 100.0  # Laplacian variance threshold
        
        # Adaptive confidence thresholds
        self.confidence_thresholds = {
            WeatherCondition.CLEAR: 0.5,
            WeatherCondition.RAIN: 0.45,
            WeatherCondition.FOG: 0.4,
            WeatherCondition.SNOW: 0.45,
            WeatherCondition.NIGHT: 0.4,
            WeatherCondition.LOW_LIGHT: 0.45
        }
    
    def analyze_brightness(self, frame: np.ndarray) -> float:
        """Calculate average brightness of the frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))
    
    def analyze_contrast(self, frame: np.ndarray) -> float:
        """Calculate contrast using standard deviation."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.std(gray))
    
    def analyze_blur(self, frame: np.ndarray) -> float:
        """Calculate blur score using Laplacian variance."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(np.var(laplacian))
    
    def detect_rain(self, frame: np.ndarray) -> float:
        """
        Detect rain using edge detection and streak analysis.
        Returns rain intensity (0.0 to 1.0).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Sobel edge detection
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Threshold edges
        _, binary_edges = cv2.threshold(edges.astype(np.uint8), 50, 255, cv2.THRESH_BINARY)
        
        # Count vertical streaks (rain characteristic)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
        vertical_streaks = cv2.morphologyEx(binary_edges, cv2.MORPH_CLOSE, kernel)
        
        streak_ratio = np.sum(vertical_streaks > 0) / (frame.shape[0] * frame.shape[1])
        
        return min(streak_ratio * 5.0, 1.0)  # Scale to 0-1
    
    def detect_fog(self, frame: np.ndarray) -> float:
        """
        Detect fog using contrast and saturation analysis.
        Returns fog density (0.0 to 1.0).
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Low saturation indicates fog
        saturation = hsv[:, :, 1]
        low_saturation_ratio = np.sum(saturation < 50) / saturation.size
        
        # Low contrast indicates fog
        contrast = self.analyze_contrast(frame)
        contrast_ratio = min(contrast / 50.0, 1.0)
        
        # Combine indicators
        fog_score = (low_saturation_ratio * 0.7 + (1 - contrast_ratio) * 0.3)
        
        return min(fog_score, 1.0)
    
    def detect_snow(self, frame: np.ndarray) -> float:
        """
        Detect snow using brightness and texture analysis.
        Returns snow intensity (0.0 to 1.0).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # High brightness indicates snow
        brightness = self.analyze_brightness(frame)
        brightness_score = min(brightness / 200.0, 1.0)
        
        # Texture analysis (snow has uniform texture)
        texture_variance = np.var(gray[::10, ::10])  # Sample every 10th pixel
        texture_score = 1.0 - min(texture_variance / 100.0, 1.0)
        
        # Combine indicators
        snow_score = (brightness_score * 0.6 + texture_score * 0.4)
        
        return min(snow_score, 1.0)
    
    def detect_night(self, frame: np.ndarray) -> bool:
        """Detect if frame is night-time based on brightness."""
        brightness = self.analyze_brightness(frame)
        return brightness < self.brightness_threshold
    
    def classify_weather(self, frame: np.ndarray) -> WeatherAnalysis:
        """
        Classify weather condition from frame.
        
        Args:
            frame: Input BGR image
        
        Returns:
            WeatherAnalysis object with condition and metrics
        """
        # Extract features
        brightness = self.analyze_brightness(frame)
        contrast = self.analyze_contrast(frame)
        blur_score = self.analyze_blur(frame)
        rain_intensity = self.detect_rain(frame)
        fog_density = self.detect_fog(frame)
        snow_intensity = self.detect_snow(frame)
        
        # Determine condition
        condition = WeatherCondition.CLEAR
        confidence = 0.0
        
        is_night = self.detect_night(frame)
        
        if is_night:
            condition = WeatherCondition.NIGHT
            confidence = 0.9
        elif rain_intensity > self.rain_threshold:
            condition = WeatherCondition.RAIN
            confidence = rain_intensity
        elif fog_density > self.fog_threshold:
            condition = WeatherCondition.FOG
            confidence = fog_density
        elif snow_intensity > 0.3:
            condition = WeatherCondition.SNOW
            confidence = snow_intensity
        elif brightness < self.brightness_threshold * 1.5:
            condition = WeatherCondition.LOW_LIGHT
            confidence = 0.7
        else:
            condition = WeatherCondition.CLEAR
            confidence = 0.8
        
        # Get recommended confidence threshold
        recommended_threshold = self.confidence_thresholds.get(condition, 0.5)
        
        return WeatherAnalysis(
            condition=condition,
            confidence=confidence,
            brightness=brightness,
            contrast=contrast,
            blur_score=blur_score,
            rain_intensity=rain_intensity,
            fog_density=fog_density,
            recommended_confidence_threshold=recommended_threshold
        )
    
    def get_adaptive_threshold(self, frame: np.ndarray, base_threshold: float = 0.5) -> float:
        """
        Get adaptive confidence threshold based on weather condition.
        
        Args:
            frame: Input frame
            base_threshold: Base confidence threshold
        
        Returns:
            Adjusted confidence threshold
        """
        analysis = self.classify_weather(frame)
        return analysis.recommended_confidence_threshold
    
    def enhance_frame_for_condition(self, frame: np.ndarray, 
                                    condition: WeatherCondition) -> np.ndarray:
        """
        Enhance frame based on weather condition.
        
        Args:
            frame: Input BGR image
            condition: Weather condition
        
        Returns:
            Enhanced frame
        """
        enhanced = frame.copy()
        
        if condition in [WeatherCondition.NIGHT, WeatherCondition.LOW_LIGHT]:
            # CLAHE enhancement for low light
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        elif condition == WeatherCondition.FOG:
            # Contrast enhancement for fog
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        elif condition == WeatherCondition.RAIN:
            # Mild denoising for rain
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
        
        elif condition == WeatherCondition.SNOW:
            # Brightness adjustment for snow
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.1, beta=10)
        
        return enhanced
