"""CEATC Explainable Accident Incident Report Generator.

Provides structured, human-readable incident reports based on verification,
severity, motion features, and track reliability assessments. Reports are
generated deterministically using templates without external LLMs.

Design principles
----------------
- Only include information actually supplied by CEATC modules.
- Never invent causes, injuries, damage, or real-world consequences.
- Clearly distinguish observations from algorithmic interpretations.
- Handle missing fields gracefully.
- Provide structured data and Markdown export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Union

from ceatc.interaction_features import PairFeatures, SingleVehicleFeatures
from ceatc.severity import SeverityResult, SeverityLevel
from ceatc.track_quality import ReliabilityResult
from ceatc.verification import VerificationResult, VerificationOutcome


# ---------------------------------------------------------------------------
# Structured report data
# ---------------------------------------------------------------------------


@dataclass
class IncidentReportData:
    """Structured data for an accident incident report."""

    # Metadata
    incident_id: Optional[str] = None
    camera_id: Optional[str] = None
    cctv_location: Optional[str] = None
    # Wall-clock datetime when verified externally, or video-relative string
    # (e.g. "T+00:00:05.650 (video-relative; frame 113 @ 20.00 FPS)") derived
    # from anchor frame and source video FPS. Never invent a wall-clock date.
    timestamp: Optional[Union[datetime, str]] = None
    video_time_seconds: Optional[float] = None
    fps: Optional[float] = None

    # Detection confidence (YOLO track observations in event window; distinct
    # from verification_evidence_score).
    detection_confidence_scores: Dict[int, float] = field(default_factory=dict)
    mean_detection_confidence: Optional[float] = None

    # Accident classification
    accident_type: str = "UNKNOWN"  # "SINGLE_VEHICLE" or "MULTI_VEHICLE"
    track_ids: List[int] = field(default_factory=list)
    vehicle_classes: Dict[int, str] = field(default_factory=dict)

    # Verification
    verification_outcome: Optional[VerificationOutcome] = None
    verification_reason: str = ""
    verification_evidence_score: float = 0.0
    verification_frame: int = 0

    # Severity
    severity_level: Optional[SeverityLevel] = None
    severity_score: float = 0.0
    severity_evidence: Dict[str, float] = field(default_factory=dict)
    severity_explanation: str = ""

    # Motion evidence (single-vehicle)
    sv_max_direction_change_deg: Optional[float] = None
    sv_max_deceleration_px_per_s2: Optional[float] = None
    sv_speed_drop_ratio: Optional[float] = None
    sv_post_event_mean_speed: Optional[float] = None
    sv_pre_event_mean_speed: Optional[float] = None
    sv_speed_ratio_post_to_pre: Optional[float] = None
    sv_analysis_window: str = ""

    # Interaction evidence (multi-vehicle)
    pair_min_centre_distance_px: Optional[float] = None
    pair_max_iou: Optional[float] = None
    pair_mean_iou: Optional[float] = None
    pair_frames_with_overlap: int = 0
    pair_common_frames: int = 0
    pair_interaction_span_frames: Optional[int] = None
    pair_combined_speed_drop_ratio: Optional[float] = None
    pair_approach_speed_px_per_s: Optional[float] = None
    pair_track_a_post_event_mean_speed: Optional[float] = None
    pair_track_b_post_event_mean_speed: Optional[float] = None
    pair_analysis_window: str = ""

    # Track reliability
    reliability_scores: Dict[int, float] = field(default_factory=dict)
    reliability_details: Dict[int, str] = field(default_factory=dict)

    # Timeline
    event_frame: Optional[int] = None
    analysis_start_frame: int = 0
    analysis_end_frame: int = 0

    # Unavailable evidence
    unavailable_features: List[str] = field(default_factory=list)

    # Final conclusion
    algorithmic_conclusion: str = ""

    # Police-style narrative description
    incident_description: str = ""


# ---------------------------------------------------------------------------
# Narrative generation for police-style incident description
# ---------------------------------------------------------------------------


def _generate_incident_description(data: IncidentReportData) -> str:
    """Generate a natural-language incident description from CEATC evidence.

    Creates a factual, police-style narrative using only the available
    evidence. Does not invent collisions, causes, fault, injuries, or damage.
    """
    accident_type = data.accident_type
    verification_outcome = data.verification_outcome
    severity_level = data.severity_level

    # Build vehicle identification
    if accident_type == "SINGLE_VEHICLE":
        track_id = data.track_ids[0] if data.track_ids else "unavailable"
        vehicle_text = f"a vehicle identified by the tracking system as Track ID {track_id}"
        vehicle_count = "one vehicle"
    else:
        track_ids = data.track_ids if data.track_ids else []
        if len(track_ids) >= 2:
            vehicle_text = f"vehicles identified by the tracking system as Track ID {track_ids[0]} and Track ID {track_ids[1]}"
            vehicle_count = "two vehicles"
        elif len(track_ids) == 1:
            vehicle_text = f"a vehicle identified by the tracking system as Track ID {track_ids[0]}"
            vehicle_count = "one vehicle"
        else:
            vehicle_text = "vehicles tracked by the system"
            vehicle_count = "multiple vehicles"

    # Build motion description based on available evidence
    motion_parts = []

    if accident_type == "SINGLE_VEHICLE":
        if data.sv_max_direction_change_deg is not None and data.sv_max_direction_change_deg > 0:
            motion_parts.append("direction changes were observed")
        if data.sv_max_deceleration_px_per_s2 is not None and data.sv_max_deceleration_px_per_s2 > 0:
            motion_parts.append("deceleration was recorded")
        if data.sv_speed_drop_ratio is not None and data.sv_speed_drop_ratio < 1.0:
            motion_parts.append("speed reduction was detected")
    else:
        if data.pair_min_centre_distance_px is not None:
            motion_parts.append("relative proximity was recorded")
        if data.pair_max_iou is not None and data.pair_max_iou > 0:
            motion_parts.append("bounding-box overlap was observed")
        if data.pair_approach_speed_px_per_s is not None and data.pair_approach_speed_px_per_s > 0:
            motion_parts.append("relative approach motion was detected")
        if data.pair_combined_speed_drop_ratio is not None and data.pair_combined_speed_drop_ratio < 1.0:
            motion_parts.append("combined speed reduction was recorded")

    motion_text = ", ".join(motion_parts) if motion_parts else "motion evidence was recorded"

    # Build verification description
    if verification_outcome:
        if verification_outcome.value == "CONFIRMED":
            verification_text = (
                "The available motion and interaction evidence met the system's "
                "accident-confirmation threshold. The event is classified as a "
                "confirmed incident based on the algorithmic assessment."
            )
        elif verification_outcome.value == "REJECTED":
            verification_text = (
                "The available evidence did not meet the system's accident-confirmation "
                "threshold and was inconsistent with an accident hypothesis. "
                "The event is classified as rejected based on the algorithmic assessment."
            )
        else:  # INSUFFICIENT_EVIDENCE
            verification_text = (
                "The available evidence did not meet the system's accident-confirmation "
                "threshold. The event is classified as an unconfirmed suspected "
                "interaction requiring manual review of the original CCTV footage."
            )
    else:
        verification_text = "The verification outcome is unavailable."

    # Build severity description
    severity_text = ""
    if severity_level:
        if severity_level.value == "HIGH":
            severity_desc = "high apparent visual severity"
        elif severity_level.value == "MODERATE":
            severity_desc = "moderate apparent visual severity"
        else:
            severity_desc = "low apparent visual severity"
        severity_text = (
            f" The apparent visual severity was assessed as {severity_desc} "
            f"based on the observed kinematic evidence."
        )
    else:
        severity_text = " Severity assessment was not available."

    # Combine into narrative
    narrative = (
        f"During the analyzed CCTV footage, {vehicle_text} were observed. "
        f"The tracking analysis recorded {motion_text} during the observation period. "
        f"{verification_text}{severity_text}"
    )

    # Add note about tracking IDs
    if data.track_ids:
        narrative += (
            " Track IDs are system-generated tracking identifiers, not vehicle "
            "registration numbers or confirmed vehicle identities."
        )

    return narrative


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_TEXT_REPLACEMENTS = {
    "â€”": "—",
    "â€“": "–",
    "â€™": "’",
    "â€œ": "“",
    "â€\x9d": "”",
    "Â": "",
    "Ã©": "é",
    "Ã¨": "è",
}


def _clean_text(value: object) -> str:
    """Normalise common mojibake sequences so location text renders correctly."""
    text = str(value) if value is not None else ""
    for malformed, corrected in _TEXT_REPLACEMENTS.items():
        text = text.replace(malformed, corrected)
    return text


def _fmt_optional(value: Optional[float], suffix: str = "") -> str:
    return "Unavailable" if value is None else f"{value:.3f}{suffix}"


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------


class IncidentReportGenerator:
    """Generates explainable incident reports from CEATC module outputs."""

    @staticmethod
    def from_single_vehicle(
        features: SingleVehicleFeatures,
        reliability: ReliabilityResult,
        verification: VerificationResult,
        severity: SeverityResult,
        *,
        incident_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        cctv_location: Optional[str] = None,
        timestamp: Optional[Union[datetime, str]] = None,
        event_frame: Optional[int] = None,
        video_time_seconds: Optional[float] = None,
        fps: Optional[float] = None,
    ) -> IncidentReportData:
        """Build report data from single-vehicle accident analysis."""
        unavailable: List[str] = []

        # Motion evidence
        if features.max_direction_change_deg is None:
            unavailable.append("max_direction_change_deg")
        if features.max_deceleration_px_per_s2 is None:
            unavailable.append("max_deceleration_px_per_s2")
        if features.speed_drop_ratio is None:
            unavailable.append("speed_drop_ratio")
        if features.post_event_mean_speed_px_per_s is None:
            unavailable.append("post_event_mean_speed_px_per_s")
        if features.pre_event_mean_speed_px_per_s is None:
            unavailable.append("pre_event_mean_speed_px_per_s")
        if features.speed_ratio_post_to_pre is None:
            unavailable.append("speed_ratio_post_to_pre")

        # Detection confidence (YOLO observation confidence, separate from verification score)
        det_conf_scores: Dict[int, float] = {}
        if reliability.indicators.detection_confidence is not None:
            det_conf_scores[reliability.track_id] = float(
                reliability.indicators.detection_confidence
            )
        mean_det_conf: Optional[float] = (
            sum(det_conf_scores.values()) / len(det_conf_scores)
            if det_conf_scores
            else None
        )
        vehicle_classes: Dict[int, str] = {}
        if reliability.dominant_class:
            vehicle_classes[reliability.track_id] = str(reliability.dominant_class)

        # Reliability details
        rel_details = {
            reliability.track_id: (
                f"combined_score={reliability.combined_score or 0:.2f}, "
                f"continuity={reliability.indicators.track_continuity or 0:.2f}, "
                f"detection_confidence={reliability.indicators.detection_confidence or 0:.2f}"
            )
        }

        # Conclusion
        if verification.outcome == VerificationOutcome.CONFIRMED:
            conclusion = (
                f"Algorithmic conclusion: Single-vehicle accident CONFIRMED. "
                f"Verification evidence score {verification.evidence_score:.2f} "
                f"met threshold. Severity assessed as {severity.severity.value if severity.severity else 'UNDETERMINED'}."
            )
        elif verification.outcome == VerificationOutcome.REJECTED:
            conclusion = (
                f"Algorithmic conclusion: Single-vehicle accident REJECTED. "
                f"Reason: {verification.reason}"
            )
        else:
            conclusion = (
                f"Algorithmic conclusion: Single-vehicle accident INSUFFICIENT_EVIDENCE. "
                f"Reason: {verification.reason}"
            )

        data = IncidentReportData(
            incident_id=incident_id,
            camera_id=camera_id,
            cctv_location=cctv_location,
            timestamp=timestamp,
            video_time_seconds=video_time_seconds,
            fps=fps,
            detection_confidence_scores=det_conf_scores,
            mean_detection_confidence=mean_det_conf,
            accident_type="SINGLE_VEHICLE",
            track_ids=[features.track_id],
            vehicle_classes=vehicle_classes,
            verification_outcome=verification.outcome,
            verification_reason=verification.reason,
            verification_evidence_score=verification.evidence_score,
            verification_frame=verification.frame,
            severity_level=severity.severity,
            severity_score=severity.score,
            severity_evidence=severity.evidence_values,
            severity_explanation=severity.explanation,
            sv_max_direction_change_deg=features.max_direction_change_deg,
            sv_max_deceleration_px_per_s2=features.max_deceleration_px_per_s2,
            sv_speed_drop_ratio=features.speed_drop_ratio,
            sv_post_event_mean_speed=features.post_event_mean_speed_px_per_s,
            sv_pre_event_mean_speed=features.pre_event_mean_speed_px_per_s,
            sv_speed_ratio_post_to_pre=features.speed_ratio_post_to_pre,
            sv_analysis_window=(
                f"frames {features.analysis_start_frame} to {features.analysis_end_frame}"
            ),
            reliability_scores={reliability.track_id: reliability.combined_score or 0.0},
            reliability_details=rel_details,
            event_frame=event_frame,
            analysis_start_frame=features.analysis_start_frame,
            analysis_end_frame=features.analysis_end_frame,
            unavailable_features=unavailable,
            algorithmic_conclusion=conclusion,
        )
        data.incident_description = _generate_incident_description(data)
        return data

    @staticmethod
    def from_pair(
        features: PairFeatures,
        reliability_a: ReliabilityResult,
        reliability_b: ReliabilityResult,
        verification: VerificationResult,
        severity: SeverityResult,
        *,
        incident_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        cctv_location: Optional[str] = None,
        timestamp: Optional[Union[datetime, str]] = None,
        event_frame: Optional[int] = None,
        video_time_seconds: Optional[float] = None,
        fps: Optional[float] = None,
    ) -> IncidentReportData:
        """Build report data from multi-vehicle accident analysis."""
        unavailable: List[str] = []

        # Interaction evidence
        if features.min_centre_distance_px is None:
            unavailable.append("min_centre_distance_px")
        if features.max_iou is None:
            unavailable.append("max_iou")
        if features.mean_iou is None:
            unavailable.append("mean_iou")
        if features.combined_speed_drop_ratio is None:
            unavailable.append("combined_speed_drop_ratio")
        if features.approach_speed_px_per_s is None:
            unavailable.append("approach_speed_px_per_s")
        if features.track_a_post_event_mean_speed_px_per_s is None:
            unavailable.append("track_a_post_event_mean_speed")
        if features.track_b_post_event_mean_speed_px_per_s is None:
            unavailable.append("track_b_post_event_mean_speed")

        # Detection confidence (YOLO observation confidence, separate from verification score)
        det_conf_scores: Dict[int, float] = {}
        vehicle_classes: Dict[int, str] = {}
        for rel in (reliability_a, reliability_b):
            if rel.indicators.detection_confidence is not None:
                det_conf_scores[rel.track_id] = float(
                    rel.indicators.detection_confidence
                )
            if rel.dominant_class:
                vehicle_classes[rel.track_id] = str(rel.dominant_class)
        mean_det_conf: Optional[float] = (
            sum(det_conf_scores.values()) / len(det_conf_scores)
            if det_conf_scores
            else None
        )

        # Reliability details
        rel_details = {}
        for rel in (reliability_a, reliability_b):
            rel_details[rel.track_id] = (
                f"combined_score={rel.combined_score or 0:.2f}, "
                f"continuity={rel.indicators.track_continuity or 0:.2f}, "
                f"detection_confidence={rel.indicators.detection_confidence or 0:.2f}"
            )

        # Conclusion
        if verification.outcome == VerificationOutcome.CONFIRMED:
            conclusion = (
                f"Algorithmic conclusion: Multi-vehicle accident CONFIRMED. "
                f"Verification evidence score {verification.evidence_score:.2f} "
                f"met threshold. Severity assessed as {severity.severity.value if severity.severity else 'UNDETERMINED'}."
            )
        elif verification.outcome == VerificationOutcome.REJECTED:
            conclusion = (
                f"Algorithmic conclusion: Multi-vehicle accident REJECTED. "
                f"Reason: {verification.reason}"
            )
        else:
            conclusion = (
                f"Algorithmic conclusion: Multi-vehicle accident INSUFFICIENT_EVIDENCE. "
                f"Reason: {verification.reason}"
            )

        data = IncidentReportData(
            incident_id=incident_id,
            camera_id=camera_id,
            cctv_location=cctv_location,
            timestamp=timestamp,
            video_time_seconds=video_time_seconds,
            fps=fps,
            detection_confidence_scores=det_conf_scores,
            mean_detection_confidence=mean_det_conf,
            accident_type="MULTI_VEHICLE",
            track_ids=[features.track_id_a, features.track_id_b],
            vehicle_classes=vehicle_classes,
            verification_outcome=verification.outcome,
            verification_reason=verification.reason,
            verification_evidence_score=verification.evidence_score,
            verification_frame=verification.frame,
            severity_level=severity.severity,
            severity_score=severity.score,
            severity_evidence=severity.evidence_values,
            severity_explanation=severity.explanation,
            pair_min_centre_distance_px=features.min_centre_distance_px,
            pair_max_iou=features.max_iou,
            pair_mean_iou=features.mean_iou,
            pair_frames_with_overlap=features.frames_with_overlap,
            pair_common_frames=features.common_frames,
            pair_interaction_span_frames=features.interaction_span_frames,
            pair_combined_speed_drop_ratio=features.combined_speed_drop_ratio,
            pair_approach_speed_px_per_s=features.approach_speed_px_per_s,
            pair_track_a_post_event_mean_speed=features.track_a_post_event_mean_speed_px_per_s,
            pair_track_b_post_event_mean_speed=features.track_b_post_event_mean_speed_px_per_s,
            pair_analysis_window=(
                f"frames {features.analysis_start_frame} to {features.analysis_end_frame}"
            ),
            reliability_scores={
                reliability_a.track_id: reliability_a.combined_score or 0.0,
                reliability_b.track_id: reliability_b.combined_score or 0.0,
            },
            reliability_details=rel_details,
            event_frame=event_frame,
            analysis_start_frame=features.analysis_start_frame,
            analysis_end_frame=features.analysis_end_frame,
            unavailable_features=unavailable,
            algorithmic_conclusion=conclusion,
        )
        data.incident_description = _generate_incident_description(data)
        return data

    @staticmethod
    def to_markdown(data: IncidentReportData) -> str:
        """Generate a Markdown-formatted incident report."""
        lines = [
            "# CEATC Accident Incident Report",
            "",
            "## Incident Information",
        ]

        # Metadata
        if data.incident_id:
            lines.append(f"- **Incident ID:** {data.incident_id}")
        if data.camera_id:
            lines.append(f"- **Camera ID:** {_clean_text(data.camera_id)}")
        if data.cctv_location:
            lines.append(f"- **CCTV Location:** {_clean_text(data.cctv_location)}")
        if data.timestamp is not None:
            if isinstance(data.timestamp, datetime):
                lines.append(f"- **Timestamp (Wall-Clock):** {data.timestamp.isoformat()}")
            else:
                lines.append(f"- **Video-Relative Timestamp (not wall-clock):** {data.timestamp}")
        if data.mean_detection_confidence is not None:
            lines.append(
                f"- **Mean YOLO Detection Confidence:** {data.mean_detection_confidence:.3f}"
            )
        lines.append(f"- **Accident Type:** {data.accident_type}")
        lines.append(f"- **Track IDs:** {', '.join(map(str, data.track_ids))}")
        lines.append("")

        # Vehicle involvement
        lines.append("## Vehicle Involvement")
        lines.append("")
        if data.accident_type == "SINGLE_VEHICLE":
            track_id = data.track_ids[0] if data.track_ids else "Unavailable"
            lines.append("One tracked vehicle is involved in this single-vehicle assessment.")
            lines.append("")
            lines.append("| Vehicle | ByteTrack ID | Involvement | Observed Motion Evidence |")
            lines.append("|---|---|---|---|")
            motion_summary = (
                f"Direction change: {_fmt_optional(data.sv_max_direction_change_deg, ' deg')}; "
                f"deceleration: {_fmt_optional(data.sv_max_deceleration_px_per_s2, ' px/s²')}; "
                f"speed drop ratio: {_fmt_optional(data.sv_speed_drop_ratio)}; "
                f"post/pre-event speed ratio: {_fmt_optional(data.sv_speed_ratio_post_to_pre)}"
            )
            lines.append(
                f"| Vehicle 1 | {track_id} | Single tracked vehicle assessed for this incident | {motion_summary} |")
            lines.append("")
            lines.append(
                "This report describes motion abnormalities observed for the single tracked "
                "vehicle only. It does not describe a collision between multiple vehicles.")
        else:
            lines.append(
                "The assessment involves the tracked vehicles listed below. Track IDs are "
                "tracker-generated identities, not ground-truth vehicle registrations or roles.")
            lines.append("")
            lines.append("| Vehicle | ByteTrack ID | Involvement |")
            lines.append("|---|---|---|")
            for index, track_id in enumerate(data.track_ids, start=1):
                lines.append(
                    f"| Vehicle {index} | {track_id} | Vehicle tracked during the analyzed interaction window |")
            lines.append("")
            if len(data.track_ids) >= 2:
                lines.append(
                    f"**Interacting vehicle pair:** Track {data.track_ids[0]} ↔ Track {data.track_ids[1]}")
            lines.append("")
            lines.append("**Relative interaction and motion evidence:**")
            lines.append(
                f"- Relative approach rate: {_fmt_optional(data.pair_approach_speed_px_per_s, ' px/s')}")
            lines.append(
                f"- Minimum centre distance: {_fmt_optional(data.pair_min_centre_distance_px, ' px')}")
            lines.append(
                f"- Maximum bounding-box IoU: {_fmt_optional(data.pair_max_iou)}")
            lines.append(
                f"- Mean bounding-box IoU: {_fmt_optional(data.pair_mean_iou)}")
            lines.append(
                f"- Frames with bounding-box overlap: {data.pair_frames_with_overlap} of {data.pair_common_frames} common frames")
            lines.append(
                f"- Interaction persistence: {_fmt_optional(data.pair_interaction_span_frames, ' frames') if data.pair_interaction_span_frames is not None else 'Unavailable'}")
            lines.append(
                f"- Combined post-approach speed-drop ratio: {_fmt_optional(data.pair_combined_speed_drop_ratio)}")
            lines.append(
                f"- Post-interaction mean speed, Track {data.track_ids[0] if data.track_ids else 'A'}: {_fmt_optional(data.pair_track_a_post_event_mean_speed, ' px/s')}")
            lines.append(
                f"- Post-interaction mean speed, Track {data.track_ids[1] if len(data.track_ids) > 1 else 'B'}: {_fmt_optional(data.pair_track_b_post_event_mean_speed, ' px/s')}")
        lines.append("")
        lines.append(
            "All displacement, speed and acceleration values in this report are image-plane, "
            "pixel-derived measurements computed from bounding-box centres. They are not "
            "physical speeds, physical accelerations, or real-world distances.")
        lines.append("")

        # Verification
        lines.append("## Verification Result")
        lines.append(f"- **Outcome:** {data.verification_outcome.value if data.verification_outcome else 'N/A'}")
        lines.append(f"- **Reason:** {data.verification_reason}")
        lines.append(f"- **Evidence Score:** {data.verification_evidence_score:.3f}")
        lines.append(f"- **Decision Frame:** {data.verification_frame}")
        lines.append("")

        # Severity
        lines.append("## Severity Assessment")
        if data.severity_level:
            lines.append(f"- **Severity Level:** {data.severity_level.value}")
        else:
            lines.append("- **Severity Level:** UNDETERMINED")
        lines.append(f"- **Severity Score:** {data.severity_score:.3f}")
        lines.append(f"- **Explanation:** {_clean_text(data.severity_explanation)}")
        if data.severity_evidence:
            lines.append("- **Evidence Values:**")
            for key, value in data.severity_evidence.items():
                lines.append(f"  - {key}: {value:.3f}")
        lines.append("")

        # Motion evidence (single-vehicle)
        if data.accident_type == "SINGLE_VEHICLE":
            lines.append("## Motion Evidence (Single Vehicle)")
            lines.append(f"- **Analysis Window:** {data.sv_analysis_window}")
            if data.sv_max_direction_change_deg is not None:
                lines.append(f"- **Max Direction Change:** {data.sv_max_direction_change_deg:.2f} degrees")
            if data.sv_max_deceleration_px_per_s2 is not None:
                lines.append(f"- **Max Deceleration:** {data.sv_max_deceleration_px_per_s2:.2f} px/s²")
            if data.sv_speed_drop_ratio is not None:
                lines.append(f"- **Speed Drop Ratio:** {data.sv_speed_drop_ratio:.3f}")
            if data.sv_pre_event_mean_speed is not None:
                lines.append(f"- **Pre-Event Mean Speed:** {data.sv_pre_event_mean_speed:.2f} px/s")
            if data.sv_post_event_mean_speed is not None:
                lines.append(f"- **Post-Event Mean Speed:** {data.sv_post_event_mean_speed:.2f} px/s")
            lines.append("")

        # Interaction evidence (multi-vehicle)
        if data.accident_type == "MULTI_VEHICLE":
            lines.append("## Interaction Evidence (Multi-Vehicle)")
            lines.append(f"- **Analysis Window:** {data.pair_analysis_window}")
            lines.append(f"- **Common Frames:** {data.pair_common_frames}")
            if data.pair_min_centre_distance_px is not None:
                lines.append(f"- **Min Centre Distance:** {data.pair_min_centre_distance_px:.2f} px")
            if data.pair_max_iou is not None:
                lines.append(f"- **Max Bounding Box IoU:** {data.pair_max_iou:.3f}")
            if data.pair_mean_iou is not None:
                lines.append(f"- **Mean Bounding Box IoU:** {data.pair_mean_iou:.3f}")
            lines.append(f"- **Frames with Overlap:** {data.pair_frames_with_overlap}")
            if data.pair_interaction_span_frames is not None:
                lines.append(f"- **Interaction Span:** {data.pair_interaction_span_frames} frames")
            if data.pair_combined_speed_drop_ratio is not None:
                lines.append(f"- **Combined Speed Drop Ratio:** {data.pair_combined_speed_drop_ratio:.3f}")
            lines.append("")

        # Track reliability
        lines.append("## Track Reliability")
        for track_id, score in data.reliability_scores.items():
            details = data.reliability_details.get(track_id, "")
            lines.append(f"- **Track {track_id}:** score={score:.3f}, {details}")
        lines.append("")

        # Timeline
        lines.append("## Event Timeline")
        lines.append(f"- **Analysis Start Frame:** {data.analysis_start_frame}")
        lines.append(f"- **Analysis End Frame:** {data.analysis_end_frame}")
        if data.event_frame is not None:
            lines.append(f"- **Event Frame:** {data.event_frame}")
        lines.append("")

        # Unavailable evidence
        if data.unavailable_features:
            lines.append("## Unavailable Evidence")
            lines.append("The following features could not be computed:")
            for feature in data.unavailable_features:
                lines.append(f"- {feature}")
            lines.append("")

        # Conclusion
        lines.append("## Algorithmic Conclusion")
        lines.append(_clean_text(data.algorithmic_conclusion))
        lines.append("")

        # Disclaimer
        lines.append("---")
        lines.append("")
        lines.append("**Disclaimer:** This report is generated algorithmically based on kinematic evidence from video tracking. It does not infer injuries, deaths, physical damage, or real-world consequences. Observations are distinguished from interpretations where possible.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def generate_single_vehicle_report(
    features: SingleVehicleFeatures,
    reliability: ReliabilityResult,
    verification: VerificationResult,
    severity: SeverityResult,
    *,
    incident_id: Optional[str] = None,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    timestamp: Optional[datetime] = None,
    event_frame: Optional[int] = None,
) -> str:
    """Generate a Markdown report for a single-vehicle accident."""
    data = IncidentReportGenerator.from_single_vehicle(
        features=features,
        reliability=reliability,
        verification=verification,
        severity=severity,
        incident_id=incident_id,
        camera_id=camera_id,
        cctv_location=cctv_location,
        timestamp=timestamp,
        event_frame=event_frame,
    )
    return IncidentReportGenerator.to_markdown(data)


def generate_pair_report(
    features: PairFeatures,
    reliability_a: ReliabilityResult,
    reliability_b: ReliabilityResult,
    verification: VerificationResult,
    severity: SeverityResult,
    *,
    incident_id: Optional[str] = None,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    timestamp: Optional[datetime] = None,
    event_frame: Optional[int] = None,
) -> str:
    """Generate a Markdown report for a multi-vehicle accident."""
    data = IncidentReportGenerator.from_pair(
        features=features,
        reliability_a=reliability_a,
        reliability_b=reliability_b,
        verification=verification,
        severity=severity,
        incident_id=incident_id,
        camera_id=camera_id,
        cctv_location=cctv_location,
        timestamp=timestamp,
        event_frame=event_frame,
    )
    return IncidentReportGenerator.to_markdown(data)
