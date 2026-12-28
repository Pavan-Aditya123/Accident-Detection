"""End-to-end trajectory-based accident detection pipeline orchestrator.

Consumes ByteTrack CSV outputs produced by ``ceatc.video_runner.VideoRunner``,
keeps **confirmed**, **insufficient-evidence**, and **rejected** candidates
strictly separated, suppresses duplicate single-vehicle events explained by a
confirmed pair interaction, and outputs ``IncidentReportData`` objects ready
for the existing XAI and police investigation PDF modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ceatc.io.tracks import TrackDataset
from ceatc.io.trajectories import TrajectoryPoint, build_trajectories
from ceatc.verification import VerificationOutcome, VerificationResult
from ceatc.xai_report import IncidentReportData

from trajectory_detection.adapters import build_incident_report
from trajectory_detection.config import TrajectoryPipelineConfig
from trajectory_detection.interaction_detector import (
    extract_pair_interaction,
    find_suspicious_pairs,
)
from trajectory_detection.preprocessing import (
    NormalizedTrack,
    bbox_diag,
    bbox_iou,
    build_normalized_track,
    centre_distance_px,
    passes_global_track_gate,
)
from trajectory_detection.single_vehicle_detector import extract_single_vehicle_event
from trajectory_detection.verifier import CandidateDecision, TrajectoryVerifier


@dataclass
class TrajectoryPipelineResult:
    """Result container keeping confirmed, insufficient, and rejected separate.

    Exposes ``single_vehicle_incidents`` and ``multi_vehicle_incidents``
    (containing **CONFIRMED** incidents only), ``rejected_single_vehicle`` and
    ``rejected_multi_vehicle`` integer counts, and ``annotated_video_path`` to
    stay drop-in compatible with ``server.py`` and ``VideoRunner``.
    """

    camera_id: Optional[str]
    cctv_location: Optional[str]
    fps: float
    total_tracks: int
    total_observations: int

    # Strictly CONFIRMED incidents only (ready for alerts, XAI, and PDF).
    single_vehicle_incidents: List[IncidentReportData] = field(default_factory=list)
    multi_vehicle_incidents: List[IncidentReportData] = field(default_factory=list)

    # Separated non-confirmed candidate buckets (never promoted to alerts).
    insufficient_single_vehicle: List[CandidateDecision] = field(default_factory=list)
    insufficient_multi_vehicle: List[CandidateDecision] = field(default_factory=list)
    rejected_single_vehicle_candidates: List[CandidateDecision] = field(
        default_factory=list
    )
    rejected_multi_vehicle_candidates: List[CandidateDecision] = field(
        default_factory=list
    )

    # Tracks dropped during the global reliability / duration pre-filter.
    filtered_tracks: Dict[int, str] = field(default_factory=dict)

    # Compatibility counters for callers expecting CEATC PipelineResult fields.
    rejected_single_vehicle: int = 0
    rejected_multi_vehicle: int = 0

    # Annotated video path attached by VideoRunner after inference.
    annotated_video_path: Optional[str] = None

    # Explicit analysis status ("completed" or "failed") and fatal error detail.
    analysis_status: str = "completed"
    analysis_error: Optional[str] = None
    skipped_invalid_boxes: int = 0

    # Non-fatal errors collected during analysis.
    errors: List[str] = field(default_factory=list)


class TrajectoryPipeline:
    """Orchestrates trajectory-based accident detection on ByteTrack CSVs."""

    def __init__(self, config: Optional[TrajectoryPipelineConfig] = None):
        self.config = config or TrajectoryPipelineConfig()
        self.verifier = TrajectoryVerifier(
            window_cfg=self.config.window,
            pair_cfg=self.config.pair,
            sv_cfg=self.config.single_vehicle,
            config=self.config.verification,
        )

    def reset(self) -> None:
        self.verifier.reset()

    def analyze_video(
        self,
        csv_path: str | Path,
        fps: float,
        *,
        camera_id: Optional[str] = None,
        cctv_location: Optional[str] = None,
        event_frame: Optional[int] = None,  # Retained for VideoRunner call signature
        window_start: Optional[int] = None,
        window_end: Optional[int] = None,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> TrajectoryPipelineResult:
        """Run trajectory-based detection and verification on a ByteTrack CSV."""
        del event_frame  # Anchor frames are detected automatically per candidate.
        self.verifier.reset()

        result = TrajectoryPipelineResult(
            camera_id=camera_id,
            cctv_location=cctv_location,
            fps=fps,
            total_tracks=0,
            total_observations=0,
        )

        try:
            dataset = TrackDataset.load_csv(
                csv_path,
                allow_empty=True,
                skip_invalid_boxes=True,
                frame_size=frame_size,
            )
            result.skipped_invalid_boxes = dataset.skipped_invalid_boxes
            result.total_observations = len(dataset.observations)
            result.total_tracks = len(dataset.track_ids)

            # Valid header-only CSV (or all boxes skipped as degenerate):
            # completed analysis with zero vehicles and zero incidents.
            if not dataset.observations:
                result.analysis_status = "completed"
                return result

            raw_trajectories = build_trajectories(dataset)

            # Preprocess and apply global track-quality pre-filter.
            eligible_tracks: Dict[int, NormalizedTrack] = {}
            for track_id, trajectory in raw_trajectories.items():
                try:
                    norm_track = build_normalized_track(
                        trajectory,
                        fps,
                        self.config.window,
                        window_start=window_start,
                        window_end=window_end,
                    )
                    ok, reason = passes_global_track_gate(
                        norm_track, fps, self.config.quality
                    )
                    if ok:
                        eligible_tracks[track_id] = norm_track
                    else:
                        result.filtered_tracks[track_id] = reason
                except Exception as exc:
                    result.errors.append(
                        f"Track {track_id} preprocessing failed: {exc}"
                    )

            # Run multi-vehicle branch FIRST so confirmed pairs can suppress
            # redundant single-vehicle alerts for the same event window.
            self._run_multi_vehicle(eligible_tracks, fps, result)
            self._run_single_vehicle(
                eligible_tracks, fps, result, raw_trajectories=raw_trajectories
            )

        except Exception as exc:
            result.analysis_status = "failed"
            result.analysis_error = str(exc)
            result.errors.append(f"Trajectory pipeline failed: {exc}")
            # Never emit confirmed incidents from a failed analysis run.
            result.single_vehicle_incidents.clear()
            result.multi_vehicle_incidents.clear()

        result.rejected_single_vehicle = len(result.rejected_single_vehicle_candidates)
        result.rejected_multi_vehicle = len(result.rejected_multi_vehicle_candidates)
        return result

    @staticmethod
    def _pair_rank_key(decision: CandidateDecision) -> Tuple[float, ...]:
        """Deterministic ranking key favoring mutual, pair-local, close interactions."""
        comps = decision.component_scores
        event = decision.event
        evidence = decision.verification.evidence_score
        mutual_inv = comps.get("mutual_involvement", 0.0)
        avg_inv = 0.5 * (
            comps.get("involvement_a", 0.0) + comps.get("involvement_b", 0.0)
        )
        spatial_q = comps.get("spatial_quality", comps.get("spatial_support", 0.0))
        impact_iou = getattr(event, "impact_max_iou", None)
        if impact_iou is None:
            impact_iou = getattr(event, "max_iou", None) or 0.0
        impact_d = getattr(event, "impact_min_d_norm", None)
        if impact_d is None:
            impact_d = getattr(event, "min_d_norm", None)
        dist_tie = float(impact_d) if impact_d is not None else 999.0

        rank_score = (
            0.40 * evidence
            + 0.30 * mutual_inv
            + 0.15 * avg_inv
            + 0.15 * spatial_q
        )
        tid_a, tid_b = decision.track_ids[0], decision.track_ids[1]
        return (
            round(rank_score, 6),
            round(mutual_inv, 6),
            round(evidence, 6),
            round(float(impact_iou), 6),
            -round(dist_tie, 6),
            -float(decision.anchor_frame),
            -float(tid_a),
            -float(tid_b),
        )

    @staticmethod
    def _pairs_compete_same_event(
        cand: CandidateDecision, winner: CandidateDecision, cooldown_frames: int
    ) -> bool:
        """True if two confirmed pairs represent the same event or share a track in-window."""
        cand_ids = set(cand.track_ids)
        win_ids = set(winner.track_ids)
        if not (cand_ids & win_ids):
            return False

        # Same exact pair within cooldown window.
        if cand_ids == win_ids and abs(cand.anchor_frame - winner.anchor_frame) <= cooldown_frames:
            return True

        # Different pairs sharing a vehicle during overlapping event windows or cooldown.
        if abs(cand.anchor_frame - winner.anchor_frame) <= cooldown_frames:
            return True
        c_start = getattr(cand.event, "analysis_start_frame", cand.anchor_frame)
        c_end = getattr(cand.event, "analysis_end_frame", cand.anchor_frame)
        w_start = getattr(winner.event, "analysis_start_frame", winner.anchor_frame)
        w_end = getattr(winner.event, "analysis_end_frame", winner.anchor_frame)
        return c_start <= w_end and w_start <= c_end

    def _run_multi_vehicle(
        self,
        tracks: Dict[int, NormalizedTrack],
        fps: float,
        result: TrajectoryPipelineResult,
    ) -> None:
        pairs = find_suspicious_pairs(tracks, fps, self.config.pair)
        confirmed_candidates: List[CandidateDecision] = []

        # Pass 1: verify all candidate pairs without committing order-dependent state.
        for tid_a, tid_b in pairs:
            try:
                event = extract_pair_interaction(
                    tracks[tid_a],
                    tracks[tid_b],
                    fps,
                    self.config.window,
                    self.config.quality,
                    self.config.pair,
                )
                if event is None:
                    continue

                decision = self.verifier.verify_pair(
                    event, fps, record_state=False
                )
                outcome = decision.verification.outcome

                if outcome == VerificationOutcome.CONFIRMED:
                    confirmed_candidates.append(decision)
                elif outcome == VerificationOutcome.INSUFFICIENT_EVIDENCE:
                    self.verifier.record_ambiguous_pair(decision)
                    result.insufficient_multi_vehicle.append(decision)
                else:
                    result.rejected_multi_vehicle_candidates.append(decision)
            except Exception as exc:
                result.errors.append(
                    f"Multi-vehicle analysis failed for pair ({tid_a}, {tid_b}): {exc}"
                )

        # Pass 2: rank confirmed pairs globally (independent of track-ID order).
        ranked_candidates = sorted(
            confirmed_candidates,
            key=self._pair_rank_key,
            reverse=True,
        )

        # Pass 3: resolve competing pairs sharing a vehicle in the same event.
        cooldown_frames = max(
            1, round(self.config.verification.dedup_cooldown_s * fps)
        )
        selected: List[CandidateDecision] = []
        for cand in ranked_candidates:
            superseded_by = next(
                (
                    winner
                    for winner in selected
                    if self._pairs_compete_same_event(
                        cand, winner, cooldown_frames
                    )
                ),
                None,
            )
            if superseded_by is not None:
                result.rejected_multi_vehicle_candidates.append(
                    CandidateDecision(
                        accident_type="MULTI_VEHICLE",
                        track_ids=cand.track_ids,
                        anchor_frame=cand.anchor_frame,
                        verification=VerificationResult(
                            outcome=VerificationOutcome.REJECTED,
                            reason=(
                                f"Superseded by higher-ranked competing pair "
                                f"{superseded_by.track_ids} (anchor frame "
                                f"{superseded_by.anchor_frame}, score="
                                f"{superseded_by.verification.evidence_score:.2f})."
                            ),
                            evidence_score=cand.verification.evidence_score,
                            reliability_scores=cand.verification.reliability_scores,
                            frame=cand.anchor_frame,
                        ),
                        component_scores=cand.component_scores,
                        event=cand.event,
                    )
                )
                continue

            selected.append(cand)
            self.verifier.record_confirmed_pair(cand)
            tid_a, tid_b = cand.track_ids[0], cand.track_ids[1]
            incident_id = f"{result.camera_id or 'CAM'}_MV_{tid_a}_{tid_b}"
            report = build_incident_report(
                cand,
                incident_id=incident_id,
                camera_id=result.camera_id,
                cctv_location=result.cctv_location,
                fps=fps,
                pair_cfg=self.config.pair,
                sv_cfg=self.config.single_vehicle,
                sev_cfg=self.config.severity,
            )
            result.multi_vehicle_incidents.append(report)

    def _find_meaningful_nearby_interaction(
        self,
        track_id: int,
        anchor_frame: int,
        analysis_start_frame: int,
        raw_trajectories: Dict[int, List[TrajectoryPoint]],
        fps: float,
    ) -> Optional[str]:
        """Check raw tracks (including globally filtered ones) for interaction.

        Requires meaningful spatial interaction inside the local impact window
        around ``anchor_frame`` so genuinely isolated single-vehicle accidents
        with another vehicle merely nearby are NOT suppressed.
        """
        sv_points = raw_trajectories.get(track_id)
        if not sv_points:
            return None

        pair_cfg = self.config.pair
        hit_half = max(1, round(self.config.window.impact_half_window_s * fps))
        hit_start = anchor_frame - hit_half
        hit_end = anchor_frame + hit_half
        sv_by_frame = {p.frame: p for p in sv_points}

        best_reason: Optional[str] = None
        best_rank = -1.0

        for other_id, other_points in raw_trajectories.items():
            if other_id == track_id or not other_points:
                continue

            other_by_frame = {p.frame: p for p in other_points}
            impact_frames = sorted(
                f for f in other_by_frame
                if hit_start <= f <= hit_end and f in sv_by_frame
            )
            if not impact_frames:
                continue

            impact_ious: List[float] = []
            impact_d_norms: List[float] = []
            for f in impact_frames:
                pt_a = sv_by_frame[f]
                pt_b = other_by_frame[f]
                impact_ious.append(bbox_iou(pt_a, pt_b))
                scale = 0.5 * (bbox_diag(pt_a) + bbox_diag(pt_b))
                if scale > 0.0:
                    impact_d_norms.append(centre_distance_px(pt_a, pt_b) / scale)

            overlap_frames = sum(1 for iou in impact_ious if iou > 0.0)
            max_iou = max(impact_ious) if impact_ious else 0.0
            min_d = min(impact_d_norms) if impact_d_norms else None

            # Condition 1: direct bounding-box overlap inside impact window.
            direct_overlap = (
                overlap_frames >= 2
                or max_iou >= 0.5 * pair_cfg.iou_support_scale
            )

            # Condition 2: close proximity with active closing approach.
            closing_close = False
            if (
                min_d is not None
                and min_d <= pair_cfg.proximity_support_scale_d_norm
            ):
                pre_common = sorted(
                    f for f in other_by_frame
                    if analysis_start_frame <= f <= hit_end and f in sv_by_frame
                )
                if len(pre_common) >= 2:
                    f0, f1 = pre_common[0], pre_common[-1]
                    elapsed = (f1 - f0) / fps
                    if elapsed > 0.0:
                        s0 = 0.5 * (
                            bbox_diag(sv_by_frame[f0]) + bbox_diag(other_by_frame[f0])
                        )
                        s1 = 0.5 * (
                            bbox_diag(sv_by_frame[f1]) + bbox_diag(other_by_frame[f1])
                        )
                        if s0 > 0.0 and s1 > 0.0:
                            d0 = centre_distance_px(sv_by_frame[f0], other_by_frame[f0]) / s0
                            d1 = centre_distance_px(sv_by_frame[f1], other_by_frame[f1]) / s1
                            closing_rate = (d0 - d1) / elapsed
                            if closing_rate >= pair_cfg.min_closing_rate_norm:
                                closing_close = True

            # Condition 3: very tight proximity across >= 2 frames in impact window
            # (captures sideswipes / low-closing-rate contact with fragmented tracks).
            tight_contact = (
                len(impact_frames) >= 2
                and min_d is not None
                and min_d <= 0.75 * pair_cfg.proximity_support_scale_d_norm
            )

            if not (direct_overlap or closing_close or tight_contact):
                continue

            rank = max_iou + (
                1.0 / (1.0 + min_d) if min_d is not None else 0.0
            )
            if rank > best_rank:
                best_rank = rank
                cue = (
                    f"overlap={overlap_frames} frame(s), max_iou={max_iou:.2f}"
                    if direct_overlap
                    else (
                        f"closing proximity min_d_norm={min_d:.2f}"
                        if closing_close
                        else f"tight proximity min_d_norm={min_d:.2f}"
                    )
                )
                best_reason = (
                    f"Spatial interaction with raw track {other_id} in impact "
                    f"window [{hit_start}, {hit_end}] ({cue})"
                )

        return best_reason

    def _run_single_vehicle(
        self,
        tracks: Dict[int, NormalizedTrack],
        fps: float,
        result: TrajectoryPipelineResult,
        *,
        raw_trajectories: Optional[Dict[int, List[TrajectoryPoint]]] = None,
    ) -> None:
        for track_id, track in sorted(tracks.items()):
            try:
                event = extract_single_vehicle_event(
                    track,
                    fps,
                    self.config.window,
                    self.config.quality,
                    self.config.single_vehicle,
                )
                if event is None:
                    continue

                decision = self.verifier.verify_single_vehicle(event, fps)
                outcome = decision.verification.outcome

                if outcome == VerificationOutcome.CONFIRMED:
                    nearby_reason = (
                        self._find_meaningful_nearby_interaction(
                            track_id,
                            event.anchor_frame,
                            event.analysis_start_frame,
                            raw_trajectories,
                            fps,
                        )
                        if raw_trajectories is not None
                        else None
                    )
                    if nearby_reason is not None:
                        result.insufficient_single_vehicle.append(
                            CandidateDecision(
                                accident_type="SINGLE_VEHICLE",
                                track_ids=decision.track_ids,
                                anchor_frame=decision.anchor_frame,
                                verification=VerificationResult(
                                    outcome=VerificationOutcome.INSUFFICIENT_EVIDENCE,
                                    reason=(
                                        f"Held as unverified candidate instead of "
                                        f"SINGLE_VEHICLE: {nearby_reason}. "
                                        f"Original SV reason: {decision.verification.reason}"
                                    ),
                                    evidence_score=decision.verification.evidence_score,
                                    reliability_scores=decision.verification.reliability_scores,
                                    frame=decision.anchor_frame,
                                ),
                                component_scores=decision.component_scores,
                                event=decision.event,
                            )
                        )
                        continue

                    incident_id = f"{result.camera_id or 'CAM'}_SV_{track_id}"
                    report = build_incident_report(
                        decision,
                        incident_id=incident_id,
                        camera_id=result.camera_id,
                        cctv_location=result.cctv_location,
                        fps=fps,
                        pair_cfg=self.config.pair,
                        sv_cfg=self.config.single_vehicle,
                        sev_cfg=self.config.severity,
                    )
                    result.single_vehicle_incidents.append(report)
                elif outcome == VerificationOutcome.INSUFFICIENT_EVIDENCE:
                    result.insufficient_single_vehicle.append(decision)
                else:
                    result.rejected_single_vehicle_candidates.append(decision)
            except Exception as exc:
                result.errors.append(
                    f"Single-vehicle analysis failed for track {track_id}: {exc}"
                )


def analyze_tracking_csv(
    csv_path: str | Path,
    fps: float,
    *,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    config: Optional[TrajectoryPipelineConfig] = None,
) -> TrajectoryPipelineResult:
    """Convenience entry point for one-shot ByteTrack CSV analysis."""
    pipeline = TrajectoryPipeline(config)
    return pipeline.analyze_video(
        csv_path=csv_path,
        fps=fps,
        camera_id=camera_id,
        cctv_location=cctv_location,
    )
