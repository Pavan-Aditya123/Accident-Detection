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
from ceatc.io.trajectories import build_trajectories
from ceatc.verification import VerificationOutcome
from ceatc.xai_report import IncidentReportData

from trajectory_detection.adapters import build_incident_report
from trajectory_detection.config import TrajectoryPipelineConfig
from trajectory_detection.interaction_detector import (
    extract_pair_interaction,
    find_suspicious_pairs,
)
from trajectory_detection.preprocessing import (
    NormalizedTrack,
    build_normalized_track,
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
            self._run_single_vehicle(eligible_tracks, fps, result)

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

    def _run_multi_vehicle(
        self,
        tracks: Dict[int, NormalizedTrack],
        fps: float,
        result: TrajectoryPipelineResult,
    ) -> None:
        pairs = find_suspicious_pairs(tracks, fps, self.config.pair)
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

                decision = self.verifier.verify_pair(event, fps)
                outcome = decision.verification.outcome

                if outcome == VerificationOutcome.CONFIRMED:
                    incident_id = f"{result.camera_id or 'CAM'}_MV_{tid_a}_{tid_b}"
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
                    result.multi_vehicle_incidents.append(report)
                elif outcome == VerificationOutcome.INSUFFICIENT_EVIDENCE:
                    result.insufficient_multi_vehicle.append(decision)
                else:
                    result.rejected_multi_vehicle_candidates.append(decision)
            except Exception as exc:
                result.errors.append(
                    f"Multi-vehicle analysis failed for pair ({tid_a}, {tid_b}): {exc}"
                )

    def _run_single_vehicle(
        self,
        tracks: Dict[int, NormalizedTrack],
        fps: float,
        result: TrajectoryPipelineResult,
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
