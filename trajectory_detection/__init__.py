"""Trajectory-based accident detection package (CEATC replacement).

Reuses existing ByteTrack CSV I/O, gap-aware motion computation, per-track
reliability assessment, verification enums/results, severity result types, and
XAI/PDF report generation without modifying those modules.

All default thresholds in ``trajectory_detection.config`` are provisional and
must be calibrated on expanded labeled data (positives and hard negatives).
"""

from trajectory_detection.adapters import (
    assess_pair_kinematic,
    assess_single_vehicle_kinematic,
    build_incident_report,
    pair_event_to_features,
    single_vehicle_event_to_features,
)
from trajectory_detection.config import (
    KinematicSeverityConfig,
    PairDetectionConfig,
    SingleVehicleConfig,
    TrackQualityConfig,
    TrajectoryPipelineConfig,
    VerificationConfig,
    WindowConfig,
)
from trajectory_detection.interaction_detector import (
    PairInteractionEvent,
    extract_pair_interaction,
    find_suspicious_pairs,
)
from trajectory_detection.pipeline import (
    TrajectoryPipeline,
    TrajectoryPipelineResult,
    analyze_tracking_csv,
)
from trajectory_detection.preprocessing import (
    NormalizedStep,
    NormalizedTrack,
    assess_local_reliability,
    build_normalized_track,
    passes_global_track_gate,
)
from trajectory_detection.single_vehicle_detector import (
    SingleVehicleEvent,
    extract_single_vehicle_event,
)
from trajectory_detection.verifier import CandidateDecision, TrajectoryVerifier

__version__ = "0.1.0"

__all__ = [
    "CandidateDecision",
    "KinematicSeverityConfig",
    "NormalizedStep",
    "NormalizedTrack",
    "PairDetectionConfig",
    "PairInteractionEvent",
    "SingleVehicleConfig",
    "SingleVehicleEvent",
    "TrackQualityConfig",
    "TrajectoryPipeline",
    "TrajectoryPipelineConfig",
    "TrajectoryPipelineResult",
    "TrajectoryVerifier",
    "VerificationConfig",
    "WindowConfig",
    "analyze_tracking_csv",
    "assess_local_reliability",
    "assess_pair_kinematic",
    "assess_single_vehicle_kinematic",
    "build_incident_report",
    "build_normalized_track",
    "extract_pair_interaction",
    "extract_single_vehicle_event",
    "find_suspicious_pairs",
    "pair_event_to_features",
    "passes_global_track_gate",
    "single_vehicle_event_to_features",
]
