"""CEATC Severity Assessment Module.

Provides apparent visual severity assessment for accident candidates based on
motion and interaction evidence. This module does not infer injuries, deaths,
physical damage, or actual collision force. It assesses severity based on
observable kinematic evidence only.

Design principles
----------------
- Severity is based on motion evidence, not vehicle count alone.
- Missing or unreliable evidence is handled gracefully.
- Weights and thresholds are configurable and marked as provisional.
- Results include human-readable explanations for debugging.
- Compatible with existing CEATC feature modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

from ceatc.interaction_features import PairFeatures, SingleVehicleFeatures
from ceatc.track_quality import ReliabilityResult


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SeverityLevel(Enum):
    """Apparent visual severity based on kinematic evidence."""
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"


class AssessmentState(Enum):
    """State of the severity assessment."""
    PENDING_ASSESSMENT = "PENDING_ASSESSMENT"
    UNDETERMINED = "UNDETERMINED"
    ASSESSED = "ASSESSED"


# ---------------------------------------------------------------------------
# Configuration (provisional defaults)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeverityConfig:
    """Configurable weights and thresholds for severity assessment.

    NOTE: All default values are provisional and should be tuned based on
    empirical validation with ground-truth severity labels.
    """

    # Single-vehicle severity weights
    sv_deceleration_weight: float = 0.5
    sv_speed_drop_weight: float = 0.3
    sv_direction_change_weight: float = 0.2

    # Pairwise severity weights
    pair_overlap_weight: float = 0.4
    pair_proximity_weight: float = 0.3
    pair_combined_speed_drop_weight: float = 0.3

    # Severity score thresholds (provisional)
    low_threshold: float = 0.3
    moderate_threshold: float = 0.6

    # Reliability threshold (below this, severity is UNDETERMINED)
    reliability_threshold: float = 0.5

    # Minimum evidence required for assessment
    min_evidence_features: int = 2


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class SeverityResult:
    """Result of a severity assessment."""

    severity: Optional[SeverityLevel]
    state: AssessmentState
    score: float
    evidence_values: Dict[str, float]
    reliability_score: float
    explanation: str


# ---------------------------------------------------------------------------
# Assessment functions
# ---------------------------------------------------------------------------


def assess_single_vehicle(
    features: SingleVehicleFeatures,
    reliability: ReliabilityResult,
    config: Optional[SeverityConfig] = None,
) -> SeverityResult:
    """Assess apparent visual severity for a single-vehicle accident.

    Parameters
    ----------
    features:
        Single-vehicle motion features from interaction_features module.
    reliability:
        Track reliability assessment from track_quality module.
    config:
        Optional configuration with weights and thresholds.

    Returns
    -------
    A SeverityResult containing the assessed severity level, state, score,
    evidence values, reliability score, and human-readable explanation.
    """
    cfg = config or SeverityConfig()

    # Check reliability
    rel_score = reliability.combined_score or 0.0
    if rel_score < cfg.reliability_threshold:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values={},
            reliability_score=rel_score,
            explanation=f"Reliability too low ({rel_score:.2f} < {cfg.reliability_threshold})",
        )

    # Collect evidence
    evidence: Dict[str, float] = {}

    # Deceleration evidence
    if features.max_deceleration_px_per_s2 is not None:
        decel_norm = min(1.0, features.max_deceleration_px_per_s2 / 500.0)
        evidence["deceleration"] = decel_norm

    # Speed drop evidence
    if features.speed_drop_ratio is not None:
        evidence["speed_drop"] = features.speed_drop_ratio

    # Direction change evidence
    if features.max_direction_change_deg is not None:
        dir_norm = min(1.0, features.max_direction_change_deg / 45.0)
        evidence["direction_change"] = dir_norm

    # Check minimum evidence
    if len(evidence) < cfg.min_evidence_features:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values=evidence,
            reliability_score=rel_score,
            explanation=f"Insufficient evidence features ({len(evidence)} < {cfg.min_evidence_features})",
        )

    # Compute weighted score
    score = 0.0
    if "deceleration" in evidence:
        score += evidence["deceleration"] * cfg.sv_deceleration_weight
    if "speed_drop" in evidence:
        score += evidence["speed_drop"] * cfg.sv_speed_drop_weight
    if "direction_change" in evidence:
        score += evidence["direction_change"] * cfg.sv_direction_change_weight

    # Determine severity level
    if score < cfg.low_threshold:
        severity = SeverityLevel.LOW
    elif score < cfg.moderate_threshold:
        severity = SeverityLevel.MODERATE
    else:
        severity = SeverityLevel.HIGH

    explanation = (
        f"Severity {severity.value} (score {score:.2f}): "
        f"deceleration={evidence.get('deceleration', 0):.2f}, "
        f"speed_drop={evidence.get('speed_drop', 0):.2f}, "
        f"direction_change={evidence.get('direction_change', 0):.2f}"
    )

    return SeverityResult(
        severity=severity,
        state=AssessmentState.ASSESSED,
        score=score,
        evidence_values=evidence,
        reliability_score=rel_score,
        explanation=explanation,
    )


def assess_pair(
    features: PairFeatures,
    reliability_a: ReliabilityResult,
    reliability_b: ReliabilityResult,
    config: Optional[SeverityConfig] = None,
) -> SeverityResult:
    """Assess apparent visual severity for a multi-vehicle accident.

    Parameters
    ----------
    features:
        Pairwise interaction features from interaction_features module.
    reliability_a, reliability_b:
        Track reliability assessments for both vehicles.
    config:
        Optional configuration with weights and thresholds.

    Returns
    -------
    A SeverityResult containing the assessed severity level, state, score,
    evidence values, reliability score, and human-readable explanation.
    """
    cfg = config or SeverityConfig()

    # Check reliability for both tracks
    rel_a = reliability_a.combined_score or 0.0
    rel_b = reliability_b.combined_score or 0.0
    avg_rel = (rel_a + rel_b) / 2.0

    if avg_rel < cfg.reliability_threshold:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values={},
            reliability_score=avg_rel,
            explanation=f"Average reliability too low ({avg_rel:.2f} < {cfg.reliability_threshold})",
        )

    # Collect evidence
    evidence: Dict[str, float] = {}

    # Overlap evidence
    if features.max_iou is not None:
        evidence["overlap"] = features.max_iou

    # Proximity evidence
    if features.min_centre_distance_px is not None:
        prox_norm = max(0.0, 1.0 - features.min_centre_distance_px / 50.0)
        evidence["proximity"] = prox_norm

    # Combined speed drop evidence
    if features.combined_speed_drop_ratio is not None:
        evidence["combined_speed_drop"] = features.combined_speed_drop_ratio

    # Check minimum evidence
    if len(evidence) < cfg.min_evidence_features:
        return SeverityResult(
            severity=None,
            state=AssessmentState.UNDETERMINED,
            score=0.0,
            evidence_values=evidence,
            reliability_score=avg_rel,
            explanation=f"Insufficient evidence features ({len(evidence)} < {cfg.min_evidence_features})",
        )

    # Compute weighted score
    score = 0.0
    if "overlap" in evidence:
        score += evidence["overlap"] * cfg.pair_overlap_weight
    if "proximity" in evidence:
        score += evidence["proximity"] * cfg.pair_proximity_weight
    if "combined_speed_drop" in evidence:
        score += evidence["combined_speed_drop"] * cfg.pair_combined_speed_drop_weight

    # Determine severity level
    if score < cfg.low_threshold:
        severity = SeverityLevel.LOW
    elif score < cfg.moderate_threshold:
        severity = SeverityLevel.MODERATE
    else:
        severity = SeverityLevel.HIGH

    explanation = (
        f"Severity {severity.value} (score {score:.2f}): "
        f"overlap={evidence.get('overlap', 0):.2f}, "
        f"proximity={evidence.get('proximity', 0):.2f}, "
        f"combined_speed_drop={evidence.get('combined_speed_drop', 0):.2f}"
    )

    return SeverityResult(
        severity=severity,
        state=AssessmentState.ASSESSED,
        score=score,
        evidence_values=evidence,
        reliability_score=avg_rel,
        explanation=explanation,
    )
