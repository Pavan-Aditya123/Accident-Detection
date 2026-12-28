"""Configuration dataclasses for trajectory-based accident detection.

All numeric weights, ratios, and thresholds in this module are **provisional
starting values**, not empirically calibrated detection boundaries. They must
be evaluated and tuned on an expanded set of labeled positive and hard-negative
videos (including normal braking, traffic stops, congestion, sharp turns, and
close passing / occlusion) before claiming detection accuracy.

All kinematic thresholds are expressed in camera-relative, bounding-box-
diagonal-normalized units (vehicle-lengths, vehicle-lengths/s,
vehicle-lengths/s^2) and FPS-relative durations (seconds), rather than fixed
raw pixel counts or fixed frame counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WindowConfig:
    """FPS-relative temporal analysis windows around anchor frame t0 (PROVISIONAL)."""

    # Pre-event baseline window duration before t0 (seconds).
    pre_window_s: float = 1.5

    # Impact / transition window half-width around t0: [t0 - W_hit, t0 + W_hit] (seconds).
    impact_half_window_s: float = 0.35

    # Post-event observation window duration after t0 (seconds).
    post_window_s: float = 1.5

    # Minimum valid (non-None) speed samples required before and after t0.
    min_pre_samples: int = 5
    min_post_samples: int = 5

    # Maximum consecutive missing frames allowed before motion chains break.
    max_gap_frames: int = 3

    # Minimum centre displacement (px) below which heading direction is unreliable.
    min_displacement_px: float = 2.0

    # Odd rolling-median window length applied to valid samples to suppress jitter.
    smoothing_window: int = 3


@dataclass(frozen=True)
class TrackQualityConfig:
    """Track-level and window-local reliability gating thresholds (PROVISIONAL)."""

    # Global pre-filter thresholds applied before candidate generation.
    min_track_frames: int = 10
    min_track_seconds: float = 0.5
    min_global_reliability: float = 0.50
    min_global_continuity: float = 0.60

    # Window-local reliability gates evaluated around candidate anchor frame t0.
    min_local_reliability: float = 0.55
    min_local_continuity: float = 0.60
    max_local_gap_frames: int = 3


@dataclass(frozen=True)
class PairDetectionConfig:
    """Candidate pair selection and kinematic scale parameters (PROVISIONAL)."""

    # Minimum shared frames for a pair to be considered.
    min_common_frames: int = 5
    min_common_seconds: float = 0.25

    # Gate for suspicious interaction: pair must come within this normalized
    # centre distance (in mean bbox diagonals) or exhibit bbox overlap.
    # Spatial gate ONLY selects candidates; it is never primary accident evidence.
    max_pair_d_norm: float = 2.0

    # Minimum normalized closing rate (body-lengths/s) to count as active approach.
    min_closing_rate_norm: float = 0.15
    closing_rate_full_scale: float = 1.5

    # Normalized deceleration (body-lengths/s^2) reference scales.
    min_impact_decel_norm: float = 1.0
    decel_full_scale_norm: float = 4.0

    # Heading deflection (degrees) reference scales.
    min_heading_change_deg: float = 20.0
    heading_full_scale_deg: float = 60.0

    # Post-event speed ratio relative to pre-event median defining abnormal slowing.
    abnormal_speed_ratio: float = 0.35

    # Minimum normalized speed (body-lengths/s) required to call a vehicle "moving".
    min_moving_speed_norm: float = 0.15

    # Minimum speed-drop ratio for at least one vehicle in a pair.
    min_primary_speed_drop: float = 0.35

    # Spatial support scaling (SUPPORTING ONLY, never primary evidence).
    proximity_support_scale_d_norm: float = 1.5
    iou_support_scale: float = 0.30


@dataclass(frozen=True)
class SingleVehicleConfig:
    """Single-vehicle anchor detection and kinematic parameters (PROVISIONAL)."""

    # Minimum normalized speed (body-lengths/s) in pre-window ("moving" check).
    min_moving_speed_norm: float = 0.20

    # Anchor scoring weights used strictly to locate candidate t0.
    anchor_decel_weight: float = 0.55
    anchor_heading_weight: float = 0.45

    # Normalized deceleration (body-lengths/s^2) reference scales.
    min_impact_decel_norm: float = 1.5
    decel_full_scale_norm: float = 4.5

    # Heading deflection (degrees) reference scales.
    min_heading_change_deg: float = 25.0
    heading_full_scale_deg: float = 60.0

    # Speed drop required so sharp turns without slowing are not flagged.
    min_speed_drop_for_confirm: float = 0.45

    # Post-event speed ratio relative to pre-event median defining abnormal slowing.
    abnormal_speed_ratio: float = 0.35


@dataclass(frozen=True)
class VerificationConfig:
    """Decision thresholds, FP guards, and evidence weights (PROVISIONAL).

    Proximity and IoU are strictly supporting signals:
    - Pair spatial support weight is capped low (default 0.08).
    - Spatial support is applied ONLY when primary kinematic evidence is present.
    """

    # Multi-vehicle weights (primary kinematic weights sum to 0.92; support = 0.08).
    pair_closing_weight: float = 0.18
    pair_speed_drop_weight: float = 0.28
    pair_persistence_weight: float = 0.22
    pair_decel_weight: float = 0.14
    pair_heading_weight: float = 0.10
    pair_spatial_support_weight: float = 0.08  # Supporting only; gated behind kinematics.

    # Minimum primary (non-spatial) pair score required before spatial support counts.
    pair_min_primary_kinematic_score: float = 0.45

    # Single-vehicle weights (sum to 1.00; stricter than multi-vehicle).
    sv_speed_drop_weight: float = 0.30
    sv_decel_weight: float = 0.25
    sv_heading_weight: float = 0.25
    sv_persistence_weight: float = 0.20

    # Minimum number of available core evidence components to compute a score.
    min_pair_components: int = 4
    min_sv_components: int = 3

    # Temporal persistence guards (post-event window).
    min_persist_frames: int = 5
    min_persist_seconds: float = 0.5
    min_persist_ratio: float = 0.60

    # Recovery threshold: if post-event median speed stays above this fraction
    # of pre-event median for both tracks (close passing) or a single track
    # (sharp turn / brief brake), reject as non-accident.
    close_passing_post_speed_ratio: float = 0.65
    sharp_turn_post_speed_ratio: float = 0.60

    # Confirmation & insufficient-evidence boundaries.
    pair_confirm_threshold: float = 0.60
    pair_insufficient_threshold: float = 0.40
    sv_confirm_threshold: float = 0.65
    sv_insufficient_threshold: float = 0.45

    # Cooldown window (seconds) to merge duplicate events on the same track(s).
    dedup_cooldown_s: float = 2.0


@dataclass(frozen=True)
class KinematicSeverityConfig:
    """Kinematic-first apparent visual severity weights & thresholds (PROVISIONAL).

    Replaces the old CEATC proximity/IoU-heavy defaults. Measures apparent
    visual severity from image-plane kinematics only; does not infer injuries,
    fatalities, physical damage, or real collision force.
    """

    # Multi-vehicle severity weights (kinematics dominate; spatial support capped at 0.08).
    pair_speed_drop_weight: float = 0.34
    pair_decel_weight: float = 0.26
    pair_persistence_weight: float = 0.20
    pair_heading_weight: float = 0.12
    pair_spatial_support_weight: float = 0.08

    # Single-vehicle severity weights.
    sv_decel_weight: float = 0.35
    sv_speed_drop_weight: float = 0.30
    sv_heading_weight: float = 0.20
    sv_persistence_weight: float = 0.15

    # Severity level boundaries (provisional).
    moderate_threshold: float = 0.40
    high_threshold: float = 0.70

    # Minimum reliability and evidence features required for assessment.
    reliability_threshold: float = 0.50
    min_evidence_features: int = 2


@dataclass(frozen=True)
class TrajectoryPipelineConfig:
    """Top-level configuration aggregating all trajectory-detection configs."""

    window: WindowConfig = field(default_factory=WindowConfig)
    quality: TrackQualityConfig = field(default_factory=TrackQualityConfig)
    pair: PairDetectionConfig = field(default_factory=PairDetectionConfig)
    single_vehicle: SingleVehicleConfig = field(default_factory=SingleVehicleConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    severity: KinematicSeverityConfig = field(default_factory=KinematicSeverityConfig)
