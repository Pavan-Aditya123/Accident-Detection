"""CEATC Offline Video Analysis Pipeline.

Integrates CEATC modules into a single usable pipeline for accident detection
from ByteTrack CSV outputs. The pipeline loads tracking data, builds trajectories,
assesses reliability, extracts motion and interaction features, verifies accidents,
assesses severity, and generates explainable reports.

Design principles
----------------
- Reuses existing module implementations without duplication.
- Handles missing evidence and insufficient reliability gracefully.
- Prevents duplicate incident reports for the same event.
- Keeps single-vehicle and multi-vehicle analysis branches separate.
- Provisional thresholds are configurable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ceatc.interaction_features import (
    PairFeatures,
    SingleVehicleFeatures,
    extract_pair_features,
    extract_single_vehicle_features,
)
from ceatc.io.tracks import TrackDataset
from ceatc.io.trajectories import build_trajectories
from ceatc.motion_features import compute_motion_features
from ceatc.severity import SeverityConfig, SeverityResult, assess_pair, assess_single_vehicle
from ceatc.track_quality import ReliabilityResult, assess_track
from ceatc.verification import VerificationConfig, VerificationEngine, VerificationResult
from ceatc.xai_report import IncidentReportData, generate_pair_report, generate_single_vehicle_report


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the CEATC pipeline."""

    # Verification configuration
    verification_config: VerificationConfig = field(default_factory=VerificationConfig)

    # Severity configuration
    severity_config: SeverityConfig = field(default_factory=SeverityConfig)

    # Motion feature parameters
    max_gap_frames: int = 3
    min_displacement_px: float = 2.0

    # Pair selection parameters
    min_common_frames_for_pair: int = 5
    max_centre_distance_px: float = 200.0  # Only consider pairs within this distance


# ---------------------------------------------------------------------------
# Pipeline result
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """Result of running the CEATC pipeline on a video."""

    camera_id: Optional[str]
    cctv_location: Optional[str]
    fps: float
    total_tracks: int
    total_observations: int

    # Single-vehicle incidents
    single_vehicle_incidents: List[IncidentReportData] = field(default_factory=list)

    # Multi-vehicle incidents
    multi_vehicle_incidents: List[IncidentReportData] = field(default_factory=list)

    # Rejected candidates (for debugging)
    rejected_single_vehicle: int = 0
    rejected_multi_vehicle: int = 0

    # Annotated video produced by the YOLO26s + ByteTrack pass (absolute path)
    annotated_video_path: Optional[str] = None

    # Errors
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


class CEATCPipeline:
    """Main pipeline for offline video accident analysis."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.verification_engine = VerificationEngine(self.config.verification_config)

    def analyze_video(
        self,
        csv_path: str | Path,
        fps: float,
        *,
        camera_id: Optional[str] = None,
        cctv_location: Optional[str] = None,
        event_frame: Optional[int] = None,
        window_start: Optional[int] = None,
        window_end: Optional[int] = None,
    ) -> PipelineResult:
        """Run the full CEATC pipeline on a ByteTrack CSV.

        Parameters
        ----------
        csv_path:
            Path to the ByteTrack tracking CSV file.
        fps:
            Video frame rate in frames per second.
        camera_id:
            Optional camera identifier for reporting.
        cctv_location:
            Optional CCTV location description.
        event_frame:
            Optional reference frame for pre/post-event analysis.
        window_start:
            Optional analysis window start frame.
        window_end:
            Optional analysis window end frame.

        Returns
        -------
        A PipelineResult containing all detected incidents and metadata.
        """
        result = PipelineResult(
            camera_id=camera_id,
            cctv_location=cctv_location,
            fps=fps,
            total_tracks=0,
            total_observations=0,
        )

        try:
            # Step 1: Load and validate tracking observations
            dataset = TrackDataset.load_csv(csv_path)
            result.total_observations = len(dataset.observations)
            result.total_tracks = len(dataset.track_ids)

            # Step 2: Build trajectories
            trajectories = build_trajectories(dataset)

            # Step 3: Assess track reliability for all tracks
            reliability_results: Dict[int, ReliabilityResult] = {}
            for track_id, trajectory in trajectories.items():
                try:
                    rel = assess_track(
                        trajectory,
                        window_start=window_start,
                        window_end=window_end,
                    )
                    reliability_results[track_id] = rel
                except Exception as e:
                    result.errors.append(f"Track {track_id} reliability assessment failed: {e}")

            # Step 4: Single-vehicle analysis
            self._analyze_single_vehicles(
                trajectories,
                reliability_results,
                fps,
                event_frame,
                window_start,
                window_end,
                result,
            )

            # Step 5: Multi-vehicle analysis
            self._analyze_multi_vehicles(
                trajectories,
                reliability_results,
                fps,
                event_frame,
                window_start,
                window_end,
                result,
            )

        except Exception as e:
            result.errors.append(f"Pipeline failed: {e}")

        return result

    def _analyze_single_vehicles(
        self,
        trajectories: Dict[int, List],
        reliability_results: Dict[int, ReliabilityResult],
        fps: float,
        event_frame: Optional[int],
        window_start: Optional[int],
        window_end: Optional[int],
        result: PipelineResult,
    ) -> None:
        """Analyze single-vehicle accident candidates."""
        for track_id, trajectory in trajectories.items():
            if len(trajectory) < 5:  # Skip very short tracks
                continue

            rel = reliability_results.get(track_id)
            if rel is None:
                continue

            try:
                # Extract motion features
                features = extract_single_vehicle_features(
                    trajectory,
                    fps,
                    window_start=window_start,
                    window_end=window_end,
                    event_frame=event_frame,
                    max_gap_frames=self.config.max_gap_frames,
                    min_displacement_px=self.config.min_displacement_px,
                )

                # Verify
                verification = self.verification_engine.verify_single_vehicle(
                    features, rel, frame=window_end or trajectory[-1].frame
                )

                if verification.outcome.value == "REJECTED":
                    result.rejected_single_vehicle += 1
                    continue

                # Assess severity
                severity = assess_single_vehicle(
                    features, rel, config=self.config.severity_config
                )

                # Generate report
                incident_id = f"{result.camera_id or 'CAM'}_SV_{track_id}"
                report_data = IncidentReportGenerator.from_single_vehicle(
                    features=features,
                    reliability=rel,
                    verification=verification,
                    severity=severity,
                    incident_id=incident_id,
                    camera_id=result.camera_id,
                    cctv_location=result.cctv_location,
                    event_frame=event_frame,
                )

                result.single_vehicle_incidents.append(report_data)

            except Exception as e:
                result.errors.append(f"Single-vehicle analysis failed for track {track_id}: {e}")

    def _analyze_multi_vehicles(
        self,
        trajectories: Dict[int, List],
        reliability_results: Dict[int, ReliabilityResult],
        fps: float,
        event_frame: Optional[int],
        window_start: Optional[int],
        window_end: Optional[int],
        result: PipelineResult,
    ) -> None:
        """Analyze multi-vehicle accident candidates."""
        track_ids = list(trajectories.keys())

        # Generate plausible pairs
        pairs = self._generate_pairs(track_ids, trajectories)

        for track_a, track_b in pairs:
            rel_a = reliability_results.get(track_a)
            rel_b = reliability_results.get(track_b)

            if rel_a is None or rel_b is None:
                continue

            try:
                # Extract pair features
                features = extract_pair_features(
                    trajectories[track_a],
                    trajectories[track_b],
                    fps,
                    window_start=window_start,
                    window_end=window_end,
                    event_frame=event_frame,
                    max_gap_frames=self.config.max_gap_frames,
                    min_displacement_px=self.config.min_displacement_px,
                )

                # Verify
                verification = self.verification_engine.verify_pair(
                    features, rel_a, rel_b, frame=window_end or max(trajectories[track_a][-1].frame, trajectories[track_b][-1].frame)
                )

                if verification.outcome.value == "REJECTED":
                    result.rejected_multi_vehicle += 1
                    continue

                # Assess severity
                severity = assess_pair(
                    features, rel_a, rel_b, config=self.config.severity_config
                )

                # Generate report
                incident_id = f"{result.camera_id or 'CAM'}_MV_{track_a}_{track_b}"
                report_data = IncidentReportGenerator.from_pair(
                    features=features,
                    reliability_a=rel_a,
                    reliability_b=rel_b,
                    verification=verification,
                    severity=severity,
                    incident_id=incident_id,
                    camera_id=result.camera_id,
                    cctv_location=result.cctv_location,
                    event_frame=event_frame,
                )

                result.multi_vehicle_incidents.append(report_data)

            except Exception as e:
                result.errors.append(f"Multi-vehicle analysis failed for pair ({track_a}, {track_b}): {e}")

    def _generate_pairs(
        self, track_ids: List[int], trajectories: Dict[int, List]
    ) -> List[Tuple[int, int]]:
        """Generate plausible vehicle pairs for interaction analysis.

        Pairs are generated based on temporal overlap and spatial proximity.
        """
        pairs = []

        for i, tid_a in enumerate(track_ids):
            for tid_b in track_ids[i + 1 :]:
                traj_a = trajectories[tid_a]
                traj_b = trajectories[tid_b]

                # Check temporal overlap
                frames_a = {p.frame for p in traj_a}
                frames_b = {p.frame for p in traj_b}
                common = frames_a & frames_b

                if len(common) < self.config.min_common_frames_for_pair:
                    continue

                # Check spatial proximity at common frames
                max_distance = 0.0
                for frame in common:
                    pt_a = next(p for p in traj_a if p.frame == frame)
                    pt_b = next(p for p in traj_b if p.frame == frame)
                    distance = ((pt_a.cx - pt_b.cx) ** 2 + (pt_a.cy - pt_b.cy) ** 2) ** 0.5
                    max_distance = max(max_distance, distance)

                if max_distance <= self.config.max_centre_distance_px:
                    pairs.append((tid_a, tid_b))

        return pairs

    def reset(self) -> None:
        """Reset verification engine state for new video."""
        self.verification_engine.reset()


# ---------------------------------------------------------------------------
# Report generator wrapper
# ---------------------------------------------------------------------------


class IncidentReportGenerator:
    """Wrapper for xai_report module to maintain compatibility."""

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
        timestamp: Optional[datetime] = None,
        event_frame: Optional[int] = None,
    ) -> IncidentReportData:
        """Build report data from single-vehicle accident analysis."""
        from ceatc.xai_report import IncidentReportGenerator as XAIGenerator

        return XAIGenerator.from_single_vehicle(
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
        timestamp: Optional[datetime] = None,
        event_frame: Optional[int] = None,
    ) -> IncidentReportData:
        """Build report data from multi-vehicle accident analysis."""
        from ceatc.xai_report import IncidentReportGenerator as XAIGenerator

        return XAIGenerator.from_pair(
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


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def analyze_video(
    csv_path: str | Path,
    fps: float,
    *,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    event_frame: Optional[int] = None,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
    config: Optional[PipelineConfig] = None,
) -> PipelineResult:
    """Convenience function for one-shot video analysis."""
    pipeline = CEATCPipeline(config)
    return pipeline.analyze_video(
        csv_path=csv_path,
        fps=fps,
        camera_id=camera_id,
        cctv_location=cctv_location,
        event_frame=event_frame,
        window_start=window_start,
        window_end=window_end,
    )
