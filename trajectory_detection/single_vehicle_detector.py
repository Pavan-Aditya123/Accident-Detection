"""Single-vehicle trajectory anomaly detection with automatic anchor frame t0.

Locates the peak normalized kinematic anomaly (sharp deceleration and/or abrupt
heading deflection while moving) and computes pre- vs. post-event motion and
persistence features so normal braking, traffic stops, and brisk turns are not
confused with single-vehicle accidents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ceatc.track_quality import ReliabilityResult

from trajectory_detection.config import (
    SingleVehicleConfig,
    TrackQualityConfig,
    WindowConfig,
)
from trajectory_detection.preprocessing import (
    NormalizedTrack,
    angular_diff_deg,
    assess_local_reliability,
    clamp01,
    compute_persistence_stats,
    max_heading_change_in_window,
    mean_or_none,
    median_or_none,
    window_frames,
)


@dataclass(frozen=True)
class SingleVehicleEvent:
    """Normalized kinematic evidence for a single-vehicle candidate event."""

    track_id: int
    anchor_frame: int
    analysis_start_frame: int
    analysis_end_frame: int
    observed_steps: int

    # Sample counts (for strict pre-/post-event sufficiency verification)
    pre_samples: int
    post_samples: int

    # Local window reliability around anchor_frame
    local_reliability: ReliabilityResult
    local_reliable: bool
    local_reliability_note: str
    class_change_warning: bool

    # Normalized kinematic features
    pre_med_speed_norm: Optional[float]
    post_med_speed_norm: Optional[float]
    speed_drop_ratio: Optional[float]
    post_speed_ratio: Optional[float]
    max_decel_norm: Optional[float]
    max_heading_change_deg: Optional[float]
    mean_heading_change_deg: Optional[float]

    # Raw pixel-space values (for xai_report / SingleVehicleFeatures adapter)
    pre_mean_speed_px_per_s: Optional[float]
    post_mean_speed_px_per_s: Optional[float]
    max_deceleration_px_per_s2: Optional[float]

    # Post-event persistence
    abnormal_post_frames: int
    valid_post_frames: int
    post_abnormal_ratio: Optional[float]
    post_abnormal_duration_s: Optional[float]

    # Continuity diagnostics inside analysis window
    max_gap_frames_in_window: Optional[int]
    gap_frames_total: int
    continuity_ratio: Optional[float]


def _detect_anchor_frame(
    track: NormalizedTrack,
    sv_cfg: SingleVehicleConfig,
    window_cfg: WindowConfig,
) -> Optional[int]:
    """Select the frame with the highest instantaneous kinematic anomaly.

    Restricts candidates to frames with valid motion steps where the vehicle is
    moving above noise floor (or decelerating from motion). Returns ``None`` if
    no meaningful kinematic anomaly exists anywhere on the track.
    """
    steps = track.steps
    best_frame: Optional[int] = None
    best_score = 0.0

    for i, step in enumerate(steps):
        decel_score = 0.0
        if step.accel_norm is not None and step.accel_norm < 0.0:
            decel_score = clamp01((-step.accel_norm) / sv_cfg.decel_full_scale_norm)

        heading_score = 0.0
        if (
            i > 0
            and step.direction_deg is not None
            and steps[i - 1].direction_deg is not None
            and step.frame - steps[i - 1].frame <= window_cfg.max_gap_frames
            and step.speed_norm_smooth is not None
            and step.speed_norm_smooth >= sv_cfg.min_moving_speed_norm
        ):
            delta = abs(angular_diff_deg(steps[i - 1].direction_deg, step.direction_deg))  # type: ignore[arg-type]
            heading_score = clamp01(delta / sv_cfg.heading_full_scale_deg)

        combined = (
            sv_cfg.anchor_decel_weight * decel_score
            + sv_cfg.anchor_heading_weight * heading_score
        )
        if combined > best_score:
            best_score = combined
            best_frame = step.frame

    # Require a non-trivial anomaly before forming a candidate event.
    if best_frame is None or best_score <= 0.05:
        return None
    return best_frame


def extract_single_vehicle_event(
    track: NormalizedTrack,
    fps: float,
    window_cfg: WindowConfig,
    quality_cfg: TrackQualityConfig,
    sv_cfg: SingleVehicleConfig,
) -> Optional[SingleVehicleEvent]:
    """Detect candidate anchor frame ``t0`` and extract single-vehicle features."""
    anchor_frame = _detect_anchor_frame(track, sv_cfg, window_cfg)
    if anchor_frame is None:
        return None

    pre_start, pre_end, hit_start, hit_end, post_start, post_end = window_frames(
        anchor_frame, fps, window_cfg
    )

    local_rel, local_ok, local_note = assess_local_reliability(
        track, pre_start, post_end, quality_cfg
    )

    pre_steps = [
        s for s in track.steps if pre_start <= s.frame <= pre_end
    ]
    post_steps = [
        s for s in track.steps if post_start <= s.frame <= post_end
    ]
    win_steps = [
        s for s in track.steps if pre_start <= s.frame <= post_end
    ]

    pre_norm_speeds = [
        s.speed_norm_smooth for s in pre_steps if s.speed_norm_smooth is not None
    ]
    post_norm_speeds = [
        s.speed_norm_smooth for s in post_steps if s.speed_norm_smooth is not None
    ]
    pre_px_speeds = [
        s.speed_px_per_s for s in pre_steps if s.speed_px_per_s is not None
    ]
    post_px_speeds = [
        s.speed_px_per_s for s in post_steps if s.speed_px_per_s is not None
    ]

    pre_med = median_or_none(pre_norm_speeds)
    post_med = median_or_none(post_norm_speeds)
    pre_px_mean = mean_or_none(pre_px_speeds)
    post_px_mean = mean_or_none(post_px_speeds)

    if pre_med is not None and pre_med > 0.0 and post_med is not None:
        speed_drop: Optional[float] = clamp01((pre_med - post_med) / pre_med)
        post_ratio: Optional[float] = clamp01(post_med / pre_med)
    else:
        speed_drop = None
        post_ratio = None

    hit_accels_norm = [
        s.accel_norm
        for s in track.steps
        if hit_start <= s.frame <= hit_end and s.accel_norm is not None
    ]
    max_decel_norm = max(0.0, -min(hit_accels_norm)) if hit_accels_norm else None

    hit_accels_px = [
        s.acceleration_px_per_s2
        for s in track.steps
        if hit_start <= s.frame <= hit_end and s.acceleration_px_per_s2 is not None
    ]
    max_decel_px = max(0.0, -min(hit_accels_px)) if hit_accels_px else None

    max_head, mean_head = max_heading_change_in_window(
        track.steps,
        hit_start,
        hit_end,
        min_speed_norm=sv_cfg.min_moving_speed_norm,
        max_gap_frames=window_cfg.max_gap_frames,
    )

    abn_frames, valid_post, abn_ratio, abn_dur_s = compute_persistence_stats(
        track.steps,
        post_start,
        post_end,
        pre_med,
        sv_cfg.abnormal_speed_ratio,
        fps,
    )

    return SingleVehicleEvent(
        track_id=track.track_id,
        anchor_frame=anchor_frame,
        analysis_start_frame=pre_start,
        analysis_end_frame=post_end,
        observed_steps=len(win_steps),
        pre_samples=len(pre_norm_speeds),
        post_samples=len(post_norm_speeds),
        local_reliability=local_rel,
        local_reliable=local_ok,
        local_reliability_note=local_note,
        class_change_warning=local_rel.class_change_count > 0,
        pre_med_speed_norm=pre_med,
        post_med_speed_norm=post_med,
        speed_drop_ratio=speed_drop,
        post_speed_ratio=post_ratio,
        max_decel_norm=max_decel_norm,
        max_heading_change_deg=max_head,
        mean_heading_change_deg=mean_head,
        pre_mean_speed_px_per_s=pre_px_mean,
        post_mean_speed_px_per_s=post_px_mean,
        max_deceleration_px_per_s2=max_decel_px,
        abnormal_post_frames=abn_frames,
        valid_post_frames=valid_post,
        post_abnormal_ratio=abn_ratio,
        post_abnormal_duration_s=abn_dur_s,
        max_gap_frames_in_window=local_rel.max_gap_in_window,
        gap_frames_total=local_rel.missing_in_window,
        continuity_ratio=local_rel.indicators.track_continuity,
    )
