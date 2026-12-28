"""Descriptive per-track reliability statistics.

For every track the module reports observed-frame count, first/last observed
frame, track-span length, missing-frame count inside that span, the maximum
consecutive run of missing frames (largest observation step minus one), mean
and median detection confidence, a detection continuity ratio (observed frames
divided by span length), and bounding-box consistency measurements (mean and
standard deviation of box width, height, and diagonal, plus total centre path
length in pixels). All values are descriptive statistics; no thresholds or
quality verdicts are applied anywhere in this module.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from ceatc.io.tracks import TrackDataset, TrackObservation
from ceatc.motion.trajectories import build_track_trajectories, geometry_of


@dataclass(frozen=True)
class TrackQuality:
    track_id: int
    class_names: str
    observed_frames: int
    first_frame: int
    last_frame: int
    span_frames: int                 # last - first + 1 (inclusive span length)
    missing_frames: int              # span_frames - observed_frames
    max_missing_gap: int             # max consecutive missing frames (max step - 1)
    mean_confidence: float
    median_confidence: float
    continuity_ratio: float          # observed_frames / span_frames
    width_mean_px: float
    width_std_px: float
    height_mean_px: float
    height_std_px: float
    diagonal_mean_px: float
    diagonal_std_px: float
    path_length_px: float            # sum of successive-observation displacements


def compute_track_quality(observations: Sequence[TrackObservation],
                          fps: float) -> TrackQuality:
    """Compute descriptive reliability statistics for one track."""
    if not observations:
        raise ValueError('cannot compute quality for an empty observation set')
    track_ids = {o.track_id for o in observations}
    if len(track_ids) != 1:
        raise ValueError(
            f'observations span multiple track IDs: {sorted(track_ids)}')
    ordered = sorted(observations, key=lambda o: o.frame)
    frames = [o.frame for o in ordered]
    observed = len(set(frames))
    first, last = frames[0], frames[-1]
    span = last - first + 1
    steps = [b - a for a, b in zip(frames, frames[1:])]
    max_missing_gap = (max(steps) - 1) if steps else 0
    confidences = [o.confidence for o in ordered]
    class_names = ','.join(sorted({o.class_name for o in ordered}))
    geometries = [geometry_of(o) for o in ordered]
    widths = [g.width for g in geometries]
    heights = [g.height for g in geometries]
    diagonals = [g.diagonal for g in geometries]
    samples = build_track_trajectories(ordered, fps)
    path_length = sum(s.displacement_px for s in samples
                      if s.displacement_px is not None)
    return TrackQuality(
        track_id=ordered[0].track_id,
        class_names=class_names,
        observed_frames=observed,
        first_frame=first,
        last_frame=last,
        span_frames=span,
        missing_frames=span - observed,
        max_missing_gap=max_missing_gap,
        mean_confidence=statistics.fmean(confidences),
        median_confidence=statistics.median(confidences),
        continuity_ratio=observed / span,
        width_mean_px=statistics.fmean(widths),
        width_std_px=statistics.pstdev(widths) if len(widths) > 1 else 0.0,
        height_mean_px=statistics.fmean(heights),
        height_std_px=statistics.pstdev(heights) if len(heights) > 1 else 0.0,
        diagonal_mean_px=statistics.fmean(diagonals),
        diagonal_std_px=statistics.pstdev(diagonals) if len(diagonals) > 1 else 0.0,
        path_length_px=path_length,
    )


def compute_all(dataset: TrackDataset, fps: float) -> List[TrackQuality]:
    """Compute per-track quality statistics for a whole dataset."""
    qualities = []
    for track_id, observations in dataset.by_track().items():
        qualities.append(compute_track_quality(observations, fps))
    qualities.sort(key=lambda q: q.track_id)
    return qualities


def quality_rows(qualities: Iterable[TrackQuality]) -> List[Dict[str, object]]:
    """Flatten quality records to plain dictionaries for CSV writing."""
    fields = list(TrackQuality.__dataclass_fields__.keys())
    return [{field: getattr(q, field) for field in fields}
            for q in qualities]
