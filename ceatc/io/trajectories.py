"""Convert validated TrackDataset observations into per-track trajectory histories.

Responsibilities
----------------
- Group observations from a TrackDataset by track_id.
- Sort each group by frame number.
- Attach derived bounding-box geometry (centre, width, height) to every frame.
- Preserve every original field from TrackObservation so callers never need to
  go back to the CSV.
- Explicitly skip missing frames without interpolation; gaps appear as
  discontinuities in the frame sequence of a TrajectoryPoint list.

What this module does NOT do
-----------------------------
- No speed, acceleration, or direction calculations (ceatc/motion layer).
- No coordinate normalisation (deferred to later CEATC steps).
- No frame interpolation or gap filling.
- No model loading, inference, or dataset extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ceatc.io.tracks import TrackDataset, TrackObservation


# ---------------------------------------------------------------------------
# Data type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryPoint:
    """One observed frame within a track's trajectory.

    Fields
    ------
    frame       : Frame index from the original CSV.
    track_id    : Tracker-assigned identity label.
    class_name  : Detected class string (e.g. ``'Car'``).
    confidence  : Detection confidence in [0, 1].
    x1, y1      : Top-left bounding-box corner (pixels).
    x2, y2      : Bottom-right bounding-box corner (pixels).
    cx, cy      : Bounding-box centre in pixel coordinates.
    width       : Bounding-box width  = x2 - x1 (pixels).
    height      : Bounding-box height = y2 - y1 (pixels).
    source_row  : 1-based CSV row number for traceability.
    source_path : Path of the originating CSV file.
    """

    frame: int
    track_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    width: float
    height: float
    source_row: int
    source_path: str


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _centre(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Return (cx, cy) for an axis-aligned bounding box."""
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _geometry(obs: TrackObservation) -> tuple[float, float, float, float]:
    """Return (cx, cy, width, height) derived from a TrackObservation."""
    cx, cy = _centre(obs.x1, obs.y1, obs.x2, obs.y2)
    return cx, cy, obs.x2 - obs.x1, obs.y2 - obs.y1


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def observation_to_point(obs: TrackObservation) -> TrajectoryPoint:
    """Convert a single TrackObservation to a TrajectoryPoint.

    All original fields are preserved. Bounding-box centre, width, and height
    are computed strictly from the stored coordinates.
    """
    cx, cy, width, height = _geometry(obs)
    return TrajectoryPoint(
        frame=obs.frame,
        track_id=obs.track_id,
        class_name=obs.class_name,
        confidence=obs.confidence,
        x1=obs.x1,
        y1=obs.y1,
        x2=obs.x2,
        y2=obs.y2,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        source_row=obs.source_row,
        source_path=obs.source_path,
    )


def build_trajectories(
    dataset: TrackDataset,
) -> Dict[int, List[TrajectoryPoint]]:
    """Build frame-sorted trajectory histories from a validated TrackDataset.

    Parameters
    ----------
    dataset:
        A fully validated TrackDataset produced by TrackDataset.load_csv().

    Returns
    -------
    A dict mapping each track_id to a list of TrajectoryPoints sorted by
    frame number.  Missing frames appear as gaps in the sequence; they are
    never filled or interpolated.  The returned dict contains every track_id
    present in the dataset, including tracks with a single observation.

    Raises
    ------
    ValueError
        If dataset is None or not a TrackDataset instance.
    """
    if dataset is None or not isinstance(dataset, TrackDataset):
        raise ValueError(
            "dataset must be a TrackDataset instance produced by "
            "TrackDataset.load_csv(); got "
            f"{type(dataset).__name__ if dataset is not None else 'None'}"
        )

    trajectories: Dict[int, List[TrajectoryPoint]] = {}

    for track_id, observations in dataset.by_track().items():
        # by_track() already sorts by frame; we sort again defensively.
        sorted_obs = sorted(observations, key=lambda o: o.frame)
        trajectories[track_id] = [observation_to_point(o) for o in sorted_obs]

    return trajectories


def trajectory_for(
    dataset: TrackDataset,
    track_id: int,
) -> List[TrajectoryPoint]:
    """Return the frame-sorted trajectory for a single track.

    Parameters
    ----------
    dataset:
        A validated TrackDataset.
    track_id:
        The integer track identity to retrieve.

    Returns
    -------
    A list of TrajectoryPoints sorted by frame number, or an empty list if
    the track_id is not present in the dataset.

    Raises
    ------
    ValueError
        If dataset is not a TrackDataset instance.
    """
    return build_trajectories(dataset).get(track_id, [])
