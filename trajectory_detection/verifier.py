"""Temporal verification engine with explicit false-positive guards.

Reuses ``VerificationOutcome``, ``VerificationState``, and
``VerificationResult`` from ``ceatc.verification`` so downstream XAI and PDF
reporting remain directly compatible.

Key guarantees
--------------
1. Proximity and IoU are strictly **supporting** signals and are NEVER counted
   unless primary kinematic evidence meets ``pair_min_primary_kinematic_score``.
2. Pre-event and post-event sample sufficiency is enforced before confirmation.
3. Explicit guards reject static scenes, close passing without disruption,
   normal braking / traffic stops without impact kinematics, and sharp turns
   without sustained slowing.
4. Temporal persistence must hold across ``min_persist_frames`` /
   ``min_persist_ratio`` of valid post-event observations.
5. Confirmed, insufficient-evidence, and rejected candidates stay strictly
   separated; duplicate events within cooldown are merged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ceatc.verification import (
    VerificationOutcome,
    VerificationResult,
    VerificationState,
)

from trajectory_detection.config import (
    PairDetectionConfig,
    SingleVehicleConfig,
    VerificationConfig,
    WindowConfig,
)
from trajectory_detection.interaction_detector import PairInteractionEvent
from trajectory_detection.preprocessing import clamp01, min_required_frames
from trajectory_detection.single_vehicle_detector import SingleVehicleEvent


@dataclass(frozen=True)
class CandidateDecision:
    """Pairs an event with its verification outcome and component breakdown."""

    accident_type: str  # "SINGLE_VEHICLE" or "MULTI_VEHICLE"
    track_ids: Tuple[int, ...]
    anchor_frame: int
    verification: VerificationResult
    component_scores: Dict[str, float]
    event: object  # PairInteractionEvent or SingleVehicleEvent


@dataclass
class TrajectoryVerifier:
    """Stateful verifier with cooldown deduplication and pair-over-SV gating."""

    window_cfg: WindowConfig = field(default_factory=WindowConfig)
    pair_cfg: PairDetectionConfig = field(default_factory=PairDetectionConfig)
    sv_cfg: SingleVehicleConfig = field(default_factory=SingleVehicleConfig)
    config: VerificationConfig = field(default_factory=VerificationConfig)

    _confirmed_events: Dict[Tuple[int, ...], List[int]] = field(
        default_factory=dict
    )
    _pair_confirmed_windows: Dict[int, List[Tuple[int, int]]] = field(
        default_factory=dict
    )
    _ambiguous_pair_windows: Dict[int, List[Tuple[int, int, str]]] = field(
        default_factory=dict
    )
    _candidate_states: Dict[Tuple[int, ...], VerificationState] = field(
        default_factory=dict
    )

    def reset(self) -> None:
        self._confirmed_events.clear()
        self._pair_confirmed_windows.clear()
        self._ambiguous_pair_windows.clear()
        self._candidate_states.clear()

    def get_candidate_state(
        self, track_ids: Tuple[int, ...]
    ) -> Optional[VerificationState]:
        key = tuple(sorted(track_ids))
        return self._candidate_states.get(key)

    @staticmethod
    def _windows_match(
        anchor_frame: int,
        win_start: int,
        win_end: int,
        start_frame: Optional[int],
        end_frame: Optional[int],
    ) -> bool:
        """True if candidate anchor/window overlaps the stored pair window."""
        if start_frame is not None and end_frame is not None:
            return start_frame <= win_end and win_start <= end_frame
        return win_start <= anchor_frame <= win_end

    def is_suppressed_by_pair(
        self,
        track_id: int,
        anchor_frame: int,
        *,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
    ) -> bool:
        """True if track_id belongs to a confirmed pair overlapping this event."""
        for win_start, win_end in self._pair_confirmed_windows.get(track_id, []):
            if self._windows_match(
                anchor_frame, win_start, win_end, start_frame, end_frame
            ):
                return True
        return False

    def get_ambiguous_pair_match(
        self,
        track_id: int,
        anchor_frame: int,
        *,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
    ) -> Optional[str]:
        """Return reason if track_id has a close INSUFFICIENT_EVIDENCE pair overlapping."""
        for win_start, win_end, reason in self._ambiguous_pair_windows.get(
            track_id, []
        ):
            if self._windows_match(
                anchor_frame, win_start, win_end, start_frame, end_frame
            ):
                return reason
        return None

    def _has_meaningful_pair_interaction(
        self, event: PairInteractionEvent
    ) -> bool:
        """True if a pair showed close proximity or overlap in the event window."""
        if event.impact_common_frames > 0:
            if (
                event.impact_frames_with_overlap >= 2
                or (
                    event.impact_max_iou is not None
                    and event.impact_max_iou >= 0.5 * self.pair_cfg.iou_support_scale
                )
            ):
                return True
            if (
                event.impact_min_d_norm is not None
                and event.impact_min_d_norm <= self.pair_cfg.proximity_support_scale_d_norm
            ):
                return True
            return False

        # Fallback for callers without impact-window stats.
        if (
            event.frames_with_overlap >= 2
            or (
                event.max_iou is not None
                and event.max_iou >= 0.5 * self.pair_cfg.iou_support_scale
            )
        ):
            return True
        return (
            event.min_d_norm is not None
            and event.min_d_norm <= self.pair_cfg.proximity_support_scale_d_norm
        )

    def record_ambiguous_pair(self, decision: CandidateDecision) -> None:
        """Record a close INSUFFICIENT_EVIDENCE pair to prevent SV mislabeling."""
        if (
            decision.accident_type != "MULTI_VEHICLE"
            or len(decision.track_ids) != 2
            or decision.verification.outcome != VerificationOutcome.INSUFFICIENT_EVIDENCE
        ):
            return
        event: PairInteractionEvent = decision.event  # type: ignore[assignment]
        if not self._has_meaningful_pair_interaction(event):
            return
        tid_a, tid_b = decision.track_ids
        note = (
            f"Overlaps ambiguous two-vehicle interaction ({tid_a}, {tid_b}) "
            f"around frame {decision.anchor_frame}: {decision.verification.reason}"
        )
        for tid in (tid_a, tid_b):
            self._ambiguous_pair_windows.setdefault(tid, []).append(
                (event.analysis_start_frame, event.analysis_end_frame, note)
            )

    def _is_duplicate(
        self, track_key: Tuple[int, ...], anchor_frame: int, fps: float
    ) -> bool:
        cooldown = max(1, round(self.config.dedup_cooldown_s * fps))
        for prev_anchor in self._confirmed_events.get(track_key, []):
            if abs(anchor_frame - prev_anchor) <= cooldown:
                return True
        return False

    def _record_confirmed(
        self,
        track_key: Tuple[int, ...],
        anchor_frame: int,
        start_frame: int,
        end_frame: int,
    ) -> None:
        self._confirmed_events.setdefault(track_key, []).append(anchor_frame)
        self._candidate_states[track_key] = VerificationState.CONFIRMED
        if len(track_key) == 2:
            for tid in track_key:
                self._pair_confirmed_windows.setdefault(tid, []).append(
                    (start_frame, end_frame)
                )

    def _weighted_score(
        self, values: Dict[str, Optional[float]], weights: Dict[str, float]
    ) -> Tuple[float, Dict[str, float], int]:
        available: Dict[str, float] = {}
        weight_sum = 0.0
        for name, w in weights.items():
            val = values.get(name)
            if val is not None:
                available[name] = clamp01(val)
                weight_sum += w
        if weight_sum <= 0.0:
            return 0.0, {}, 0
        score = sum(available[name] * weights[name] for name in available) / weight_sum
        return clamp01(score), available, len(available)

    def record_confirmed_pair(self, decision: CandidateDecision) -> None:
        """Commit a winning confirmed pair decision to dedup and SV-suppression state."""
        if decision.accident_type != "MULTI_VEHICLE" or len(decision.track_ids) != 2:
            return
        key = tuple(sorted(decision.track_ids))
        event: PairInteractionEvent = decision.event  # type: ignore[assignment]
        self._record_confirmed(
            key,
            decision.anchor_frame,
            event.analysis_start_frame,
            event.analysis_end_frame,
        )

    def _pair_track_involvement(
        self,
        *,
        pre_med: Optional[float],
        post_med: Optional[float],
        speed_drop: Optional[float],
        max_decel_norm: Optional[float],
        max_accel_norm: Optional[float],
        max_heading_deg: Optional[float],
        post_abnormal_ratio: Optional[float],
    ) -> Tuple[float, bool]:
        """Measure one track's local kinematic involvement without requiring symmetry.

        Handles decelerating vehicles, rear-ended/pushed vehicles (positive
        acceleration or stationary-to-moving jump), and sideswipes (heading
        deflection) while rejecting uninvolved parked or cruising bystanders.
        """
        drop_s = clamp01(speed_drop) if speed_drop is not None else 0.0
        decel_s = (
            clamp01(max_decel_norm / self.pair_cfg.decel_full_scale_norm)
            if max_decel_norm is not None
            else 0.0
        )
        accel_s = (
            clamp01(max_accel_norm / self.pair_cfg.decel_full_scale_norm)
            if max_accel_norm is not None
            else 0.0
        )
        head_s = (
            clamp01(max_heading_deg / self.pair_cfg.heading_full_scale_deg)
            if max_heading_deg is not None
            else 0.0
        )
        persist_s = (
            clamp01(post_abnormal_ratio) if post_abnormal_ratio is not None else 0.0
        )

        # Stopped/slow vehicle knocked into motion (e.g. rear-end impact).
        pushed_from_rest = (
            pre_med is not None
            and post_med is not None
            and pre_med < self.pair_cfg.min_moving_speed_norm
            and post_med >= self.pair_cfg.min_moving_speed_norm
        )
        push_s = (
            clamp01(
                (post_med - pre_med)  # type: ignore[operator]
                / max(self.pair_cfg.min_moving_speed_norm * 2.0, 1e-6)
            )
            if pushed_from_rest
            else 0.0
        )

        impulse_s = max(decel_s, accel_s, head_s)
        score = clamp01(
            max(
                0.40 * drop_s + 0.35 * impulse_s + 0.25 * persist_s,
                0.55 * impulse_s + 0.45 * push_s,
            )
        )

        has_response = (
            (speed_drop is not None and speed_drop >= 0.20)
            or (
                max_decel_norm is not None
                and max_decel_norm >= 0.50 * self.pair_cfg.min_impact_decel_norm
            )
            or (
                max_accel_norm is not None
                and max_accel_norm >= 0.75 * self.pair_cfg.min_impact_decel_norm
            )
            or (
                max_heading_deg is not None
                and max_heading_deg >= 0.75 * self.pair_cfg.min_heading_change_deg
            )
            or pushed_from_rest
        )
        return score, has_response

    @staticmethod
    def _pair_blend(
        val_a: Optional[float], val_b: Optional[float]
    ) -> Optional[float]:
        """Blend pair feature so one vehicle alone cannot yield full score."""
        if val_a is not None and val_b is not None:
            return clamp01(0.65 * max(val_a, val_b) + 0.35 * min(val_a, val_b))
        return clamp01(val_a) if val_a is not None else (
            clamp01(val_b) if val_b is not None else None
        )

    @staticmethod
    def _format_components(components: Dict[str, float]) -> str:
        return ", ".join(f"{k}={v:.2f}" for k, v in components.items())

    # ------------------------------------------------------------------
    # Multi-vehicle verification
    # ------------------------------------------------------------------

    def verify_pair(
        self,
        event: PairInteractionEvent,
        fps: float,
        *,
        record_state: bool = True,
    ) -> CandidateDecision:
        key = tuple(sorted((event.track_id_a, event.track_id_b)))
        rel_scores = {
            event.track_id_a: event.local_reliability_a.combined_score or 0.0,
            event.track_id_b: event.local_reliability_b.combined_score or 0.0,
        }

        def _decide(
            outcome: VerificationOutcome,
            reason: str,
            score: float = 0.0,
            components: Optional[Dict[str, float]] = None,
        ) -> CandidateDecision:
            if record_state:
                if outcome == VerificationOutcome.CONFIRMED:
                    self._record_confirmed(
                        key,
                        event.anchor_frame,
                        event.analysis_start_frame,
                        event.analysis_end_frame,
                    )
                elif key not in self._confirmed_events:
                    self._candidate_states[key] = (
                        VerificationState.CANDIDATE
                        if outcome == VerificationOutcome.INSUFFICIENT_EVIDENCE
                        else VerificationState.NORMAL
                    )
            return CandidateDecision(
                accident_type="MULTI_VEHICLE",
                track_ids=(event.track_id_a, event.track_id_b),
                anchor_frame=event.anchor_frame,
                verification=VerificationResult(
                    outcome=outcome,
                    reason=reason,
                    evidence_score=score,
                    reliability_scores=rel_scores,
                    frame=event.anchor_frame,
                ),
                component_scores=components or {},
                event=event,
            )

        # Duplicate check (applied immediately when recording inline).
        if record_state and self._is_duplicate(key, event.anchor_frame, fps):
            return _decide(
                VerificationOutcome.REJECTED,
                "Duplicate pair event within cooldown window.",
            )

        # Local window reliability guard.
        if not event.local_reliable_a or not event.local_reliable_b:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Unreliable tracking in event window: {event.local_reliability_note}",
            )

        # Strict pre-event & post-event observation sufficiency guard.
        min_pre = self.window_cfg.min_pre_samples
        min_post = self.window_cfg.min_post_samples
        if (
            event.pre_samples_a < min_pre
            or event.pre_samples_b < min_pre
            or event.post_samples_a < min_post
            or event.post_samples_b < min_post
        ):
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Insufficient pre/post observations around frame {event.anchor_frame} "
                f"(A pre={event.pre_samples_a}/post={event.post_samples_a}, "
                f"B pre={event.pre_samples_b}/post={event.post_samples_b}; "
                f"required pre>={min_pre}, post>={min_post}).",
            )

        # Static-scene guard: both vehicles already stationary before t0.
        pre_a = event.pre_med_speed_norm_a or 0.0
        pre_b = event.pre_med_speed_norm_b or 0.0
        if (
            pre_a < self.pair_cfg.min_moving_speed_norm
            and pre_b < self.pair_cfg.min_moving_speed_norm
        ):
            return _decide(
                VerificationOutcome.REJECTED,
                "Both vehicles were already slow/stationary prior to anchor frame.",
            )

        # Local spatial interaction guard: proximity/overlap must occur within
        # the impact window around anchor_frame (fallback to analysis window
        # only when impact-window stats were not populated by caller).
        if event.impact_common_frames > 0:
            local_d_norm = event.impact_min_d_norm
            local_max_iou = event.impact_max_iou
        else:
            local_d_norm = event.min_d_norm
            local_max_iou = event.max_iou
        has_local_overlap = local_max_iou is not None and local_max_iou > 0.0
        has_local_proximity = (
            local_d_norm is not None
            and local_d_norm <= self.pair_cfg.max_pair_d_norm
        )
        if not has_local_overlap and not has_local_proximity:
            return _decide(
                VerificationOutcome.REJECTED,
                f"No spatial interaction within local event window around frame "
                f"{event.anchor_frame} (local_d_norm="
                f"{f'{local_d_norm:.2f}' if local_d_norm is not None else 'None'}).",
            )

        # Close-passing / occlusion guard: spatial overlap without motion disruption.
        post_ratio_a = event.post_speed_ratio_a
        post_ratio_b = event.post_speed_ratio_b
        no_slowdown = (
            post_ratio_a is not None
            and post_ratio_b is not None
            and post_ratio_a > self.config.close_passing_post_speed_ratio
            and post_ratio_b > self.config.close_passing_post_speed_ratio
        )
        no_heading_jump = (
            event.max_heading_change_deg is None
            or event.max_heading_change_deg < self.pair_cfg.min_heading_change_deg
        )
        if no_slowdown and no_heading_jump:
            return _decide(
                VerificationOutcome.REJECTED,
                "Close passing/overlap rejected: both tracks maintained speed with no heading deflection.",
            )

        # Active closing-approach guard: ignore parallel lanes / stationary pairs.
        if (
            event.closing_rate_norm is None
            or event.closing_rate_norm < self.pair_cfg.min_closing_rate_norm
        ):
            return _decide(
                VerificationOutcome.REJECTED,
                f"No active closing approach prior to anchor frame "
                f"(closing_rate_norm={f'{event.closing_rate_norm:.2f}' if event.closing_rate_norm is not None else 'None'}).",
            )

        # Primary kinematic score (spatial support EXCLUDED first).
        # Pair-aware blending prevents one vehicle alone from generating full
        # deceleration, heading, or persistence credit for an unrelated partner.
        closing_score = clamp01(
            event.closing_rate_norm / self.pair_cfg.closing_rate_full_scale
        )
        speed_drop_score = event.combined_speed_drop
        persistence_score = self._pair_blend(
            event.post_abnormal_ratio_a, event.post_abnormal_ratio_b
        )
        decel_a_s = (
            clamp01(event.max_decel_norm_a / self.pair_cfg.decel_full_scale_norm)
            if event.max_decel_norm_a is not None
            else None
        )
        decel_b_s = (
            clamp01(event.max_decel_norm_b / self.pair_cfg.decel_full_scale_norm)
            if event.max_decel_norm_b is not None
            else None
        )
        decel_score = self._pair_blend(decel_a_s, decel_b_s)
        head_a_s = (
            clamp01(event.max_heading_change_deg_a / self.pair_cfg.heading_full_scale_deg)
            if event.max_heading_change_deg_a is not None
            else None
        )
        head_b_s = (
            clamp01(event.max_heading_change_deg_b / self.pair_cfg.heading_full_scale_deg)
            if event.max_heading_change_deg_b is not None
            else None
        )
        heading_score = self._pair_blend(head_a_s, head_b_s)

        inv_a, resp_a = self._pair_track_involvement(
            pre_med=event.pre_med_speed_norm_a,
            post_med=event.post_med_speed_norm_a,
            speed_drop=event.speed_drop_a,
            max_decel_norm=event.max_decel_norm_a,
            max_accel_norm=event.max_accel_norm_a,
            max_heading_deg=event.max_heading_change_deg_a,
            post_abnormal_ratio=event.post_abnormal_ratio_a,
        )
        inv_b, resp_b = self._pair_track_involvement(
            pre_med=event.pre_med_speed_norm_b,
            post_med=event.post_med_speed_norm_b,
            speed_drop=event.speed_drop_b,
            max_decel_norm=event.max_decel_norm_b,
            max_accel_norm=event.max_accel_norm_b,
            max_heading_deg=event.max_heading_change_deg_b,
            post_abnormal_ratio=event.post_abnormal_ratio_b,
        )
        mutual_involvement = min(inv_a, inv_b)

        primary_values: Dict[str, Optional[float]] = {
            "closing": closing_score,
            "speed_drop": speed_drop_score,
            "persistence": persistence_score,
            "decel": decel_score,
            "heading": heading_score,
        }
        primary_weights = {
            "closing": self.config.pair_closing_weight,
            "speed_drop": self.config.pair_speed_drop_weight,
            "persistence": self.config.pair_persistence_weight,
            "decel": self.config.pair_decel_weight,
            "heading": self.config.pair_heading_weight,
        }

        primary_score, components, available_count = self._weighted_score(
            primary_values, primary_weights
        )
        if available_count < self.config.min_pair_components:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Only {available_count} of {self.config.min_pair_components} required kinematic signals available "
                f"({self._format_components(components)}).",
                score=primary_score,
                components=components,
            )

        # Normal braking / traffic stop guard: require abrupt decel OR heading deflection.
        has_impact_decel = (
            event.max_decel_norm is not None
            and event.max_decel_norm >= self.pair_cfg.min_impact_decel_norm
        )
        has_heading_deflection = (
            event.max_heading_change_deg is not None
            and event.max_heading_change_deg >= self.pair_cfg.min_heading_change_deg
        )
        if not has_impact_decel and not has_heading_deflection:
            return _decide(
                VerificationOutcome.REJECTED,
                "Smooth deceleration / traffic stop rejected: no abrupt deceleration or heading deflection around anchor "
                f"({self._format_components(components)}).",
                score=primary_score,
                components=components,
            )

        # Require at least one track to experience meaningful speed drop.
        strongest_drop = max(
            d for d in (event.speed_drop_a or 0.0, event.speed_drop_b or 0.0)
        )
        if strongest_drop < self.pair_cfg.min_primary_speed_drop:
            return _decide(
                VerificationOutcome.REJECTED,
                f"Insufficient speed drop on interacting tracks (max={strongest_drop:.2f} < {self.pair_cfg.min_primary_speed_drop}).",
                score=primary_score,
                components=components,
            )

        # Pair-specific involvement guard: both vehicles must show at least
        # minimal local kinematic response (deceleration, forward push/accel,
        # heading deflection, or speed change) so an uninvolved bystander cannot
        # inherit another vehicle's collision signature.
        if not (resp_a and resp_b) or mutual_involvement < 0.15:
            return _decide(
                VerificationOutcome.REJECTED,
                f"Unilateral motion rejected: partner track lacked local collision "
                f"response (involvement A={inv_a:.2f}/resp={resp_a}, "
                f"B={inv_b:.2f}/resp={resp_b}).",
                score=primary_score,
                components=components,
            )

        # Temporal persistence guard for post-interaction abnormal slowing.
        min_persist_frames = min_required_frames(
            self.config.min_persist_frames, self.config.min_persist_seconds, fps
        )
        persist_ratio = event.best_post_abnormal_ratio or 0.0
        persists = (
            event.best_post_abnormal_frames >= min_persist_frames
            and persist_ratio >= self.config.min_persist_ratio
        )

        # Supporting spatial score computed from local event-window geometry
        # and ONLY counted when primary kinematics qualify.
        prox_support = (
            clamp01(1.0 - local_d_norm / self.pair_cfg.proximity_support_scale_d_norm)
            if local_d_norm is not None
            else 0.0
        )
        iou_support = (
            clamp01(local_max_iou / self.pair_cfg.iou_support_scale)
            if local_max_iou is not None
            else 0.0
        )
        spatial_support = max(prox_support, iou_support)

        if primary_score >= self.config.pair_min_primary_kinematic_score:
            support_w = self.config.pair_spatial_support_weight
            final_score = clamp01(
                primary_score * (1.0 - support_w) + spatial_support * support_w
            )
            components["spatial_support"] = spatial_support
        else:
            final_score = primary_score

        # Attach pair-specific diagnostics for competing-pair ranking.
        components["involvement_a"] = inv_a
        components["involvement_b"] = inv_b
        components["mutual_involvement"] = mutual_involvement
        components["spatial_quality"] = spatial_support

        detail = self._format_components(components)
        if event.class_change_warning:
            detail += " [warning: class label changed during window]"

        if not persists:
            if final_score >= self.config.pair_insufficient_threshold:
                return _decide(
                    VerificationOutcome.INSUFFICIENT_EVIDENCE,
                    f"Abnormal motion did not persist long enough "
                    f"({event.best_post_abnormal_frames}/{min_persist_frames} frames, "
                    f"ratio={persist_ratio:.2f}; {detail}).",
                    score=final_score,
                    components=components,
                )
            return _decide(
                VerificationOutcome.REJECTED,
                f"Transient slowdown rejected (no persistence; {detail}).",
                score=final_score,
                components=components,
            )

        if final_score >= self.config.pair_confirm_threshold:
            return _decide(
                VerificationOutcome.CONFIRMED,
                f"Confirmed multi-vehicle interaction (score={final_score:.2f} >= {self.config.pair_confirm_threshold}, "
                f"primary={primary_score:.2f}, persist={event.best_post_abnormal_frames} frames; {detail}).",
                score=final_score,
                components=components,
            )
        if final_score >= self.config.pair_insufficient_threshold:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Below confirmation threshold (score={final_score:.2f} < {self.config.pair_confirm_threshold}; {detail}).",
                score=final_score,
                components=components,
            )
        return _decide(
            VerificationOutcome.REJECTED,
            f"Low kinematic evidence (score={final_score:.2f} < {self.config.pair_insufficient_threshold}; {detail}).",
            score=final_score,
            components=components,
        )

    # ------------------------------------------------------------------
    # Single-vehicle verification
    # ------------------------------------------------------------------

    def verify_single_vehicle(
        self, event: SingleVehicleEvent, fps: float
    ) -> CandidateDecision:
        key = (event.track_id,)
        rel_scores = {
            event.track_id: event.local_reliability.combined_score or 0.0
        }

        def _decide(
            outcome: VerificationOutcome,
            reason: str,
            score: float = 0.0,
            components: Optional[Dict[str, float]] = None,
        ) -> CandidateDecision:
            if outcome == VerificationOutcome.CONFIRMED:
                self._record_confirmed(
                    key,
                    event.anchor_frame,
                    event.analysis_start_frame,
                    event.analysis_end_frame,
                )
            elif key not in self._confirmed_events:
                self._candidate_states[key] = (
                    VerificationState.CANDIDATE
                    if outcome == VerificationOutcome.INSUFFICIENT_EVIDENCE
                    else VerificationState.NORMAL
                )
            return CandidateDecision(
                accident_type="SINGLE_VEHICLE",
                track_ids=(event.track_id,),
                anchor_frame=event.anchor_frame,
                verification=VerificationResult(
                    outcome=outcome,
                    reason=reason,
                    evidence_score=score,
                    reliability_scores=rel_scores,
                    frame=event.anchor_frame,
                ),
                component_scores=components or {},
                event=event,
            )

        # Suppress if already explained by a confirmed multi-vehicle incident
        # (matches overlapping event windows, not just strict anchor containment).
        if self.is_suppressed_by_pair(
            event.track_id,
            event.anchor_frame,
            start_frame=event.analysis_start_frame,
            end_frame=event.analysis_end_frame,
        ):
            return _decide(
                VerificationOutcome.REJECTED,
                "Suppressed: track already attributed to a confirmed multi-vehicle incident in this window.",
            )

        if self._is_duplicate(key, event.anchor_frame, fps):
            return _decide(
                VerificationOutcome.REJECTED,
                "Duplicate single-vehicle event within cooldown window.",
            )

        if not event.local_reliable:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Unreliable tracking in event window: {event.local_reliability_note}",
            )

        # Strict pre-event & post-event observation sufficiency guard.
        if (
            event.pre_samples < self.window_cfg.min_pre_samples
            or event.post_samples < self.window_cfg.min_post_samples
        ):
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Insufficient pre/post observations around frame {event.anchor_frame} "
                f"(pre={event.pre_samples}, post={event.post_samples}; "
                f"required pre>={self.window_cfg.min_pre_samples}, post>={self.window_cfg.min_post_samples}).",
            )

        # Static / stationary vehicle guard.
        if (event.pre_med_speed_norm or 0.0) < self.sv_cfg.min_moving_speed_norm:
            return _decide(
                VerificationOutcome.REJECTED,
                "Vehicle was already slow/stationary prior to anchor frame.",
            )

        # Sharp-turn guard: brisk turn without slowing or post-turn collapse.
        has_sharp_turn = (
            event.max_heading_change_deg is not None
            and event.max_heading_change_deg >= self.sv_cfg.min_heading_change_deg
        )
        if (
            has_sharp_turn
            and event.post_speed_ratio is not None
            and event.post_speed_ratio > self.config.sharp_turn_post_speed_ratio
        ):
            return _decide(
                VerificationOutcome.REJECTED,
                f"Normal sharp turn rejected: vehicle retained speed after turning "
                f"(post_speed_ratio={event.post_speed_ratio:.2f}).",
            )

        # Normal braking / traffic stop guard: require abrupt decel spike AND heading anomaly
        # or a very abrupt decel (smooth deceleration fails min_impact_decel_norm).
        has_impact_decel = (
            event.max_decel_norm is not None
            and event.max_decel_norm >= self.sv_cfg.min_impact_decel_norm
        )
        if not has_impact_decel and not has_sharp_turn:
            return _decide(
                VerificationOutcome.REJECTED,
                "Normal braking / traffic stop rejected: no abrupt deceleration spike or heading deviation.",
            )

        if (
            event.speed_drop_ratio is None
            or event.speed_drop_ratio < self.sv_cfg.min_speed_drop_for_confirm
        ):
            return _decide(
                VerificationOutcome.REJECTED,
                f"Speed drop below single-vehicle threshold "
                f"({f'{event.speed_drop_ratio:.2f}' if event.speed_drop_ratio is not None else 'None'} < {self.sv_cfg.min_speed_drop_for_confirm}).",
            )

        values: Dict[str, Optional[float]] = {
            "speed_drop": event.speed_drop_ratio,
            "decel": (
                clamp01(event.max_decel_norm / self.sv_cfg.decel_full_scale_norm)
                if event.max_decel_norm is not None
                else None
            ),
            "heading": (
                clamp01(event.max_heading_change_deg / self.sv_cfg.heading_full_scale_deg)
                if event.max_heading_change_deg is not None
                else None
            ),
            "persistence": event.post_abnormal_ratio,
        }
        weights = {
            "speed_drop": self.config.sv_speed_drop_weight,
            "decel": self.config.sv_decel_weight,
            "heading": self.config.sv_heading_weight,
            "persistence": self.config.sv_persistence_weight,
        }
        score, components, available_count = self._weighted_score(values, weights)
        detail = self._format_components(components)
        if event.class_change_warning:
            detail += " [warning: class label changed during window]"

        if available_count < self.config.min_sv_components:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Only {available_count} of {self.config.min_sv_components} required signals available ({detail}).",
                score=score,
                components=components,
            )

        min_persist_frames = min_required_frames(
            self.config.min_persist_frames, self.config.min_persist_seconds, fps
        )
        persist_ratio = event.post_abnormal_ratio or 0.0
        persists = (
            event.abnormal_post_frames >= min_persist_frames
            and persist_ratio >= self.config.min_persist_ratio
        )
        if not persists:
            if score >= self.config.sv_insufficient_threshold:
                return _decide(
                    VerificationOutcome.INSUFFICIENT_EVIDENCE,
                    f"Abnormal motion did not persist long enough "
                    f"({event.abnormal_post_frames}/{min_persist_frames} frames, "
                    f"ratio={persist_ratio:.2f}; {detail}).",
                    score=score,
                    components=components,
                )
            return _decide(
                VerificationOutcome.REJECTED,
                f"Transient single-vehicle anomaly rejected ({detail}).",
                score=score,
                components=components,
            )

        if score >= self.config.sv_confirm_threshold:
            ambiguous_note = self.get_ambiguous_pair_match(
                event.track_id,
                event.anchor_frame,
                start_frame=event.analysis_start_frame,
                end_frame=event.analysis_end_frame,
            )
            if ambiguous_note is not None:
                return _decide(
                    VerificationOutcome.INSUFFICIENT_EVIDENCE,
                    f"Held as unverified candidate instead of SINGLE_VEHICLE: "
                    f"{ambiguous_note} ({detail}).",
                    score=score,
                    components=components,
                )
            return _decide(
                VerificationOutcome.CONFIRMED,
                f"Confirmed single-vehicle event (score={score:.2f} >= {self.config.sv_confirm_threshold}, "
                f"persist={event.abnormal_post_frames} frames; {detail}).",
                score=score,
                components=components,
            )
        if score >= self.config.sv_insufficient_threshold:
            return _decide(
                VerificationOutcome.INSUFFICIENT_EVIDENCE,
                f"Below confirmation threshold (score={score:.2f} < {self.config.sv_confirm_threshold}; {detail}).",
                score=score,
                components=components,
            )
        return _decide(
            VerificationOutcome.REJECTED,
            f"Low single-vehicle kinematic evidence (score={score:.2f} < {self.config.sv_insufficient_threshold}; {detail}).",
            score=score,
            components=components,
        )
