"""CEATC Accident Verification Module.

Provides decision logic for confirming or rejecting accident candidates based on
motion evidence, interaction evidence, and track reliability. This module does
not extract features or compute reliability; it consumes the outputs of
interaction_features and track_quality modules.

Design principles
----------------
- Evidence is accumulated temporally across frames.
- Track reliability gates evidence consideration.
- Configurable weights and thresholds allow tuning.
- Duplicate alerts are prevented by tracking confirmed state.
- Decision reasons are human-readable for debugging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from ceatc.interaction_features import PairFeatures, SingleVehicleFeatures
from ceatc.track_quality import ReliabilityResult


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VerificationOutcome(Enum):
    """Final decision on an accident candidate."""
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class VerificationState(Enum):
    """State of a candidate during verification."""
    NORMAL = "NORMAL"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationConfig:
    """Configurable weights and thresholds for verification."""

    # Single-vehicle evidence weights
    sv_direction_change_weight: float = 0.3
    sv_deceleration_weight: float = 0.4
    sv_speed_drop_weight: float = 0.3

    # Pairwise evidence weights
    pair_proximity_weight: float = 0.3
    pair_overlap_weight: float = 0.4
    pair_speed_drop_weight: float = 0.3

    # Reliability threshold (below this, evidence is ignored)
    reliability_threshold: float = 0.6

    # Evidence thresholds for confirmation
    sv_evidence_threshold: float = 0.7
    pair_evidence_threshold: float = 0.7

    # Minimum common frames for pairwise analysis
    min_common_frames: int = 5


# ---------------------------------------------------------------------------
# Candidate tracking
# ---------------------------------------------------------------------------


@dataclass
class AccidentCandidate:
    """A potential accident being tracked for verification."""

    track_ids: Tuple[int, ...]  # Single or multiple track IDs
    state: VerificationState = VerificationState.NORMAL
    evidence_score: float = 0.0
    last_update_frame: int = 0
    decision_reason: str = ""


@dataclass
class VerificationResult:
    """Result of a verification decision."""

    outcome: VerificationOutcome
    reason: str
    evidence_score: float
    reliability_scores: Dict[int, float]
    frame: int


# ---------------------------------------------------------------------------
# Verification engine
# ---------------------------------------------------------------------------


@dataclass
class VerificationEngine:
    """Main verification engine with state for duplicate prevention."""

    config: VerificationConfig = field(default_factory=VerificationConfig)
    _confirmed_tracks: Set[Tuple[int, ...]] = field(default_factory=set)
    _candidates: Dict[Tuple[int, ...], AccidentCandidate] = field(
        default_factory=dict)

    def verify_single_vehicle(
        self,
        features: SingleVehicleFeatures,
        reliability: ReliabilityResult,
        frame: int,
    ) -> VerificationResult:
        """Verify a single-vehicle accident candidate.

        Returns CONFIRMED if evidence exceeds threshold and reliability is sufficient.
        Returns REJECTED if reliability is too low.
        Returns INSUFFICIENT_EVIDENCE otherwise.
        """
        track_key = (features.track_id,)

        # Check if already confirmed (duplicate prevention)
        if track_key in self._confirmed_tracks:
            return VerificationResult(
                outcome=VerificationOutcome.REJECTED,
                reason="Already confirmed - duplicate alert prevented",
                evidence_score=0.0,
                reliability_scores={features.track_id: reliability.combined_score or 0.0},
                frame=frame,
            )

        # Check reliability threshold
        rel_score = reliability.combined_score
        if rel_score is None or rel_score < self.config.reliability_threshold:
            return VerificationResult(
                outcome=VerificationOutcome.REJECTED,
                reason=f"Track reliability too low ({rel_score or 0:.2f} < {self.config.reliability_threshold})",
                evidence_score=0.0,
                reliability_scores={features.track_id: rel_score or 0.0},
                frame=frame,
            )

        # Compute evidence score
        evidence = self._compute_single_vehicle_evidence(features)

        # Decision
        if evidence >= self.config.sv_evidence_threshold:
            self._confirmed_tracks.add(track_key)
            self._candidates[track_key] = AccidentCandidate(
                track_ids=track_key,
                state=VerificationState.CONFIRMED,
                evidence_score=evidence,
                last_update_frame=frame,
                decision_reason=f"Evidence score {evidence:.2f} >= threshold {self.config.sv_evidence_threshold}",
            )
            return VerificationResult(
                outcome=VerificationOutcome.CONFIRMED,
                reason=f"Confirmed: evidence {evidence:.2f} >= threshold {self.config.sv_evidence_threshold}",
                evidence_score=evidence,
                reliability_scores={features.track_id: rel_score},
                frame=frame,
            )
        else:
            # Update or create candidate
            if track_key in self._candidates:
                self._candidates[track_key].state = VerificationState.CANDIDATE
                self._candidates[track_key].evidence_score = evidence
                self._candidates[track_key].last_update_frame = frame
            else:
                self._candidates[track_key] = AccidentCandidate(
                    track_ids=track_key,
                    state=VerificationState.CANDIDATE,
                    evidence_score=evidence,
                    last_update_frame=frame,
                    decision_reason=f"Evidence {evidence:.2f} below threshold",
                )
            return VerificationResult(
                outcome=VerificationOutcome.INSUFFICIENT_EVIDENCE,
                reason=f"Insufficient evidence: {evidence:.2f} < threshold {self.config.sv_evidence_threshold}",
                evidence_score=evidence,
                reliability_scores={features.track_id: rel_score},
                frame=frame,
            )

    def verify_pair(
        self,
        features: PairFeatures,
        reliability_a: ReliabilityResult,
        reliability_b: ReliabilityResult,
        frame: int,
    ) -> VerificationResult:
        """Verify a multi-vehicle accident candidate.

        Returns CONFIRMED if evidence exceeds threshold and both tracks are reliable.
        Returns REJECTED if reliability is too low for either track.
        Returns INSUFFICIENT_EVIDENCE otherwise.
        """
        track_key = tuple(sorted((features.track_id_a, features.track_id_b)))

        # Check if already confirmed (duplicate prevention)
        if track_key in self._confirmed_tracks:
            return VerificationResult(
                outcome=VerificationOutcome.REJECTED,
                reason="Already confirmed - duplicate alert prevented",
                evidence_score=0.0,
                reliability_scores={
                    features.track_id_a: reliability_a.combined_score or 0.0,
                    features.track_id_b: reliability_b.combined_score or 0.0,
                },
                frame=frame,
            )

        # Check reliability threshold for both tracks
        rel_a = reliability_a.combined_score
        rel_b = reliability_b.combined_score

        if (rel_a is None or rel_a < self.config.reliability_threshold or
            rel_b is None or rel_b < self.config.reliability_threshold):
            return VerificationResult(
                outcome=VerificationOutcome.REJECTED,
                reason=f"Track reliability too low (A: {rel_a or 0:.2f}, B: {rel_b or 0:.2f} < {self.config.reliability_threshold})",
                evidence_score=0.0,
                reliability_scores={
                    features.track_id_a: rel_a or 0.0,
                    features.track_id_b: rel_b or 0.0,
                },
                frame=frame,
            )

        # Check minimum common frames
        if features.common_frames < self.config.min_common_frames:
            return VerificationResult(
                outcome=VerificationOutcome.INSUFFICIENT_EVIDENCE,
                reason=f"Insufficient common frames: {features.common_frames} < {self.config.min_common_frames}",
                evidence_score=0.0,
                reliability_scores={
                    features.track_id_a: rel_a,
                    features.track_id_b: rel_b,
                },
                frame=frame,
            )

        # Compute evidence score
        evidence = self._compute_pair_evidence(features)

        # Decision
        if evidence >= self.config.pair_evidence_threshold:
            self._confirmed_tracks.add(track_key)
            self._candidates[track_key] = AccidentCandidate(
                track_ids=track_key,
                state=VerificationState.CONFIRMED,
                evidence_score=evidence,
                last_update_frame=frame,
                decision_reason=f"Evidence score {evidence:.2f} >= threshold {self.config.pair_evidence_threshold}",
            )
            return VerificationResult(
                outcome=VerificationOutcome.CONFIRMED,
                reason=f"Confirmed: evidence {evidence:.2f} >= threshold {self.config.pair_evidence_threshold}",
                evidence_score=evidence,
                reliability_scores={
                    features.track_id_a: rel_a,
                    features.track_id_b: rel_b,
                },
                frame=frame,
            )
        else:
            # Update or create candidate
            if track_key in self._candidates:
                self._candidates[track_key].state = VerificationState.CANDIDATE
                self._candidates[track_key].evidence_score = evidence
                self._candidates[track_key].last_update_frame = frame
            else:
                self._candidates[track_key] = AccidentCandidate(
                    track_ids=track_key,
                    state=VerificationState.CANDIDATE,
                    evidence_score=evidence,
                    last_update_frame=frame,
                    decision_reason=f"Evidence {evidence:.2f} below threshold",
                )
            return VerificationResult(
                outcome=VerificationOutcome.INSUFFICIENT_EVIDENCE,
                reason=f"Insufficient evidence: {evidence:.2f} < threshold {self.config.pair_evidence_threshold}",
                evidence_score=evidence,
                reliability_scores={
                    features.track_id_a: rel_a,
                    features.track_id_b: rel_b,
                },
                frame=frame,
            )

    def _compute_single_vehicle_evidence(
        self, features: SingleVehicleFeatures
    ) -> float:
        """Compute weighted evidence score for single-vehicle features."""
        scores = []

        # Direction change evidence
        if features.max_direction_change_deg is not None:
            # Normalize: 45+ degrees is strong evidence
            dir_score = min(1.0, features.max_direction_change_deg / 45.0)
            scores.append(dir_score * self.config.sv_direction_change_weight)

        # Deceleration evidence
        if features.max_deceleration_px_per_s2 is not None:
            # Normalize: 500+ px/s^2 is strong deceleration
            decel_score = min(1.0, features.max_deceleration_px_per_s2 / 500.0)
            scores.append(decel_score * self.config.sv_deceleration_weight)

        # Speed drop evidence
        if features.speed_drop_ratio is not None:
            # Already normalized to [0, 1]
            scores.append(features.speed_drop_ratio * self.config.sv_speed_drop_weight)

        return sum(scores) if scores else 0.0

    def _compute_pair_evidence(self, features: PairFeatures) -> float:
        """Compute weighted evidence score for pairwise features."""
        scores = []

        # Proximity evidence
        if features.min_centre_distance_px is not None:
            # Normalize: < 50 pixels is strong proximity
            prox_score = max(0.0, 1.0 - features.min_centre_distance_px / 50.0)
            scores.append(prox_score * self.config.pair_proximity_weight)

        # Overlap evidence
        if features.max_iou is not None:
            # Already normalized to [0, 1]
            scores.append(features.max_iou * self.config.pair_overlap_weight)

        # Combined speed drop evidence
        if features.combined_speed_drop_ratio is not None:
            # Already normalized to [0, 1]
            scores.append(features.combined_speed_drop_ratio * self.config.pair_speed_drop_weight)

        return sum(scores) if scores else 0.0

    def get_candidate_state(self, track_ids: Tuple[int, ...]) -> Optional[VerificationState]:
        """Get current state of a candidate, or None if not tracked."""
        track_key = tuple(sorted(track_ids))
        candidate = self._candidates.get(track_key)
        return candidate.state if candidate else None

    def reset(self) -> None:
        """Reset all tracking state (useful for new video)."""
        self._confirmed_tracks.clear()
        self._candidates.clear()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def verify_single_vehicle(
    features: SingleVehicleFeatures,
    reliability: ReliabilityResult,
    frame: int,
    config: Optional[VerificationConfig] = None,
) -> VerificationResult:
    """Convenience function for single-vehicle verification without state."""
    engine = VerificationEngine(config or VerificationConfig())
    return engine.verify_single_vehicle(features, reliability, frame)


def verify_pair(
    features: PairFeatures,
    reliability_a: ReliabilityResult,
    reliability_b: ReliabilityResult,
    frame: int,
    config: Optional[VerificationConfig] = None,
) -> VerificationResult:
    """Convenience function for pairwise verification without state."""
    engine = VerificationEngine(config or VerificationConfig())
    return engine.verify_pair(features, reliability_a, reliability_b, frame)
