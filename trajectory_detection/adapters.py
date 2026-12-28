"""Adapters bridging trajectory events to severity, XAI, and police PDF formats.

Provides a **kinematic-first severity assessment** returning
``ceatc.severity.SeverityResult`` so downstream XAI and police PDF reports work
without inheriting the old CEATC proximity/IoU-heavy default weighting.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, Optional, Tuple, Union

from ceatc.interaction_features import PairFeatures, SingleVehicleFeatures
from ceatc.severity import AssessmentState, SeverityLevel, SeverityResult
from ceatc.xai_report import IncidentReportData, IncidentReportGenerator

from trajectory_detection.config import (
    KinematicSeverityConfig,
    PairDetectionConfig,
    SingleVehicleConfig,
)
from trajectory_detection.interaction_detector import PairInteractionEvent
from trajectory_detection.preprocessing import clamp01
from trajectory_detection.single_vehicle_detector import SingleVehicleEvent
from trajectory_detection.verifier import CandidateDecision


# ---------------------------------------------------------------------------
# Feature-record adapters (for ceatc.xai_report.IncidentReportGenerator)
# ---------------------------------------------------------------------------


def pair_event_to_features(event: PairInteractionEvent) -> PairFeatures:
    """Convert a ``PairInteractionEvent`` into ``PairFeatures`` for reporting."""
    return PairFeatures(
        track_id_a=event.track_id_a,
        track_id_b=event.track_id_b,
        analysis_start_frame=event.analysis_start_frame,
        analysis_end_frame=event.analysis_end_frame,
        common_frames=event.common_frames,
        min_centre_distance_px=event.min_centre_distance_px,
        frame_of_min_distance=event.frame_of_min_distance,
        approach_speed_px_per_s=event.approach_speed_px_per_s,
        distance_at_start_px=event.distance_at_start_px,
        distance_at_end_px=event.distance_at_end_px,
        max_iou=event.max_iou,
        mean_iou=event.mean_iou,
        frames_with_overlap=event.frames_with_overlap,
        track_a_speed_drop_ratio=event.speed_drop_a,
        track_b_speed_drop_ratio=event.speed_drop_b,
        combined_speed_drop_ratio=event.combined_speed_drop,
        track_a_post_event_mean_speed_px_per_s=event.post_mean_speed_px_a,
        track_b_post_event_mean_speed_px_per_s=event.post_mean_speed_px_b,
        interaction_span_frames=event.interaction_span_frames,
        interaction_density=event.interaction_density,
    )


def single_vehicle_event_to_features(
    event: SingleVehicleEvent,
) -> SingleVehicleFeatures:
    """Convert a ``SingleVehicleEvent`` into ``SingleVehicleFeatures``."""
    return SingleVehicleFeatures(
        track_id=event.track_id,
        analysis_start_frame=event.analysis_start_frame,
        analysis_end_frame=event.analysis_end_frame,
        observed_steps=event.observed_steps,
        max_direction_change_deg=event.max_heading_change_deg,
        mean_direction_change_deg=event.mean_heading_change_deg,
        max_deceleration_px_per_s2=event.max_deceleration_px_per_s2,
        speed_drop_ratio=event.speed_drop_ratio,
        post_event_mean_speed_px_per_s=event.post_mean_speed_px_per_s,
        pre_event_mean_speed_px_per_s=event.pre_mean_speed_px_per_s,
        speed_ratio_post_to_pre=event.post_speed_ratio,
        max_gap_frames_in_window=event.max_gap_frames_in_window,
        gap_frames_total=event.gap_frames_total,
        continuity_ratio=event.continuity_ratio,
    )


# ---------------------------------------------------------------------------
# Kinematic-first severity assessment (replaces proximity/IoU-heavy defaults)
# ---------------------------------------------------------------------------


def _score_to_severity(
    score: float, cfg: KinematicSeverityConfig
) -> SeverityLevel:
    if score >= cfg.high_threshold:
        return SeverityLevel.HIGH
    if score >= cfg.moderate_threshold:
        return SeverityLevel.MODERATE
    return SeverityLevel.LOW


def assess_pair_kinematic(
    event: PairInteractionEvent,
    pair_cfg: Optional[PairDetectionConfig] = None,
    sev_cfg: Optional[KinematicSeverityConfig] = None,
) -> SeverityResult:
    """Assess apparent visual severity for a pair using normalized kinematics."""
    p_cfg = pair_cfg or PairDetectionConfig()
    cfg = sev_cfg or KinematicSeverityConfig()

    rel_a = event.local_reliability_a.combined_score or 0.0
    rel_b = event.local_reliability_b.combined_score or 0.0
    avg_rel = 0.5 * (rel_a + rel_b)

    if avg_rel < cfg.reliability_threshold:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values={},
            reliability_score=avg_rel,
            explanation=f"Average local reliability too low ({avg_rel:.2f} < {cfg.reliability_threshold}).",
        )

    evidence: Dict[str, float] = {}
    if event.combined_speed_drop is not None:
        evidence["speed_drop"] = clamp01(event.combined_speed_drop)
    if event.max_decel_norm is not None:
        evidence["deceleration"] = clamp01(
            event.max_decel_norm / p_cfg.decel_full_scale_norm
        )
    if event.best_post_abnormal_ratio is not None:
        evidence["persistence"] = clamp01(event.best_post_abnormal_ratio)
    if event.max_heading_change_deg is not None:
        evidence["heading_change"] = clamp01(
            event.max_heading_change_deg / p_cfg.heading_full_scale_deg
        )

    prox_s = (
        clamp01(1.0 - event.min_d_norm / p_cfg.proximity_support_scale_d_norm)
        if event.min_d_norm is not None
        else None
    )
    iou_s = (
        clamp01(event.max_iou / p_cfg.iou_support_scale)
        if event.max_iou is not None
        else None
    )
    spatial_vals = [v for v in (prox_s, iou_s) if v is not None]
    if spatial_vals:
        evidence["spatial_support"] = max(spatial_vals)

    # Core kinematic evidence count excludes spatial_support.
    kinematic_count = sum(1 for k in evidence if k != "spatial_support")
    if kinematic_count < cfg.min_evidence_features:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values=evidence,
            reliability_score=avg_rel,
            explanation=f"Insufficient kinematic evidence features ({kinematic_count} < {cfg.min_evidence_features}).",
        )

    weights = {
        "speed_drop": cfg.pair_speed_drop_weight,
        "deceleration": cfg.pair_decel_weight,
        "persistence": cfg.pair_persistence_weight,
        "heading_change": cfg.pair_heading_weight,
        "spatial_support": cfg.pair_spatial_support_weight,
    }
    w_sum = sum(weights[k] for k in evidence)
    score = clamp01(sum(evidence[k] * weights[k] for k in evidence) / w_sum)
    level = _score_to_severity(score, cfg)

    parts = ", ".join(f"{k}={v:.2f}" for k, v in evidence.items())
    explanation = (
        f"Apparent visual severity {level.value} (kinematic score {score:.2f}; "
        f"{parts}; spatial weight capped at {cfg.pair_spatial_support_weight:.2f})."
    )
    return SeverityResult(
        severity=level,
        state=AssessmentState.ASSESSED,
        score=score,
        evidence_values=evidence,
        reliability_score=avg_rel,
        explanation=explanation,
    )


def assess_single_vehicle_kinematic(
    event: SingleVehicleEvent,
    sv_cfg: Optional[SingleVehicleConfig] = None,
    sev_cfg: Optional[KinematicSeverityConfig] = None,
) -> SeverityResult:
    """Assess apparent visual severity for a single vehicle using kinematics."""
    s_cfg = sv_cfg or SingleVehicleConfig()
    cfg = sev_cfg or KinematicSeverityConfig()

    rel_score = event.local_reliability.combined_score or 0.0
    if rel_score < cfg.reliability_threshold:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values={},
            reliability_score=rel_score,
            explanation=f"Local reliability too low ({rel_score:.2f} < {cfg.reliability_threshold}).",
        )

    evidence: Dict[str, float] = {}
    if event.max_decel_norm is not None:
        evidence["deceleration"] = clamp01(
            event.max_decel_norm / s_cfg.decel_full_scale_norm
        )
    if event.speed_drop_ratio is not None:
        evidence["speed_drop"] = clamp01(event.speed_drop_ratio)
    if event.max_heading_change_deg is not None:
        evidence["heading_change"] = clamp01(
            event.max_heading_change_deg / s_cfg.heading_full_scale_deg
        )
    if event.post_abnormal_ratio is not None:
        evidence["persistence"] = clamp01(event.post_abnormal_ratio)

    if len(evidence) < cfg.min_evidence_features:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values=evidence,
            reliability_score=rel_score,
            explanation=f"Insufficient kinematic evidence features ({len(evidence)} < {cfg.min_evidence_features}).",
        )

    weights = {
        "deceleration": cfg.sv_decel_weight,
        "speed_drop": cfg.sv_speed_drop_weight,
        "heading_change": cfg.sv_heading_weight,
        "persistence": cfg.sv_persistence_weight,
    }
    w_sum = sum(weights[k] for k in evidence)
    score = clamp01(sum(evidence[k] * weights[k] for k in evidence) / w_sum)
    level = _score_to_severity(score, cfg)

    parts = ", ".join(f"{k}={v:.2f}" for k, v in evidence.items())
    explanation = (
        f"Apparent visual severity {level.value} (kinematic score {score:.2f}; {parts})."
    )
    return SeverityResult(
        severity=level,
        state=AssessmentState.ASSESSED,
        score=score,
        evidence_values=evidence,
        reliability_score=rel_score,
        explanation=explanation,
    )


# ---------------------------------------------------------------------------
# XAI / PDF report bridge
# ---------------------------------------------------------------------------


def format_video_timestamp(
    anchor_frame: Optional[int], fps: Optional[float]
) -> Tuple[Optional[float], Optional[str]]:
    """Convert an anchor frame and video FPS to a video-relative timestamp.

    Does **not** invent a real-world calendar date or wall-clock time.
    Returns ``(video_time_seconds, formatted_label)``, or ``(None, None)``
    when the frame index or FPS is unavailable/invalid.
    """
    if (
        anchor_frame is None
        or fps is None
        or not math.isfinite(fps)
        or fps <= 0.0
        or anchor_frame < 0
    ):
        return None, None

    total_seconds = anchor_frame / fps
    whole_seconds = int(total_seconds)
    millis = int(round((total_seconds - whole_seconds) * 1000))
    if millis >= 1000:
        whole_seconds += 1
        millis -= 1000
    hours, rem = divmod(whole_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    label = (
        f"T+{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d} "
        f"(video-relative; frame {anchor_frame} @ {fps:.2f} FPS)"
    )
    return total_seconds, label


def build_incident_report(
    decision: CandidateDecision,
    *,
    incident_id: str,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    timestamp: Optional[Union[datetime, str]] = None,
    fps: Optional[float] = None,
    pair_cfg: Optional[PairDetectionConfig] = None,
    sv_cfg: Optional[SingleVehicleConfig] = None,
    sev_cfg: Optional[KinematicSeverityConfig] = None,
) -> IncidentReportData:
    """Build an ``IncidentReportData`` record ready for XAI & PDF modules."""
    video_time_seconds, video_ts_label = format_video_timestamp(
        decision.anchor_frame, fps
    )
    resolved_timestamp: Optional[Union[datetime, str]] = (
        timestamp if timestamp is not None else video_ts_label
    )

    if decision.accident_type == "MULTI_VEHICLE":
        event: PairInteractionEvent = decision.event  # type: ignore[assignment]
        features = pair_event_to_features(event)
        severity = assess_pair_kinematic(event, pair_cfg=pair_cfg, sev_cfg=sev_cfg)
        return IncidentReportGenerator.from_pair(
            features=features,
            reliability_a=event.local_reliability_a,
            reliability_b=event.local_reliability_b,
            verification=decision.verification,
            severity=severity,
            incident_id=incident_id,
            camera_id=camera_id,
            cctv_location=cctv_location,
            timestamp=resolved_timestamp,
            event_frame=event.anchor_frame,
            video_time_seconds=video_time_seconds,
            fps=fps,
        )

    sv_event: SingleVehicleEvent = decision.event  # type: ignore[assignment]
    sv_features = single_vehicle_event_to_features(sv_event)
    sv_severity = assess_single_vehicle_kinematic(
        sv_event, sv_cfg=sv_cfg, sev_cfg=sev_cfg
    )
    return IncidentReportGenerator.from_single_vehicle(
        features=sv_features,
        reliability=sv_event.local_reliability,
        verification=decision.verification,
        severity=sv_severity,
        incident_id=incident_id,
        camera_id=camera_id,
        cctv_location=cctv_location,
        timestamp=resolved_timestamp,
        event_frame=sv_event.anchor_frame,
        video_time_seconds=video_time_seconds,
        fps=fps,
    )
