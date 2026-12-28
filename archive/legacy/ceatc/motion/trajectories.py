"""Gap-aware trajectory geometry and motion measurement.

Conventions, fixed for all CEATC steps:

- Centres, widths, heights, and diagonals are computed in image pixels from
  the bounding-box coordinates of each preserved observation.
- Bbox-normalized coordinates are offsets of the centre inside its own box,
  ``(cx - x1) / width`` and ``(cy - y1) / height`` in [0, 1]; they locate the
  centre within the box, not within the frame.
- Displacement is measured between *successive observed* frames of a track.
  The actual frame gap between those observations is always carried alongside
  the displacement, and speeds divide by that gap. Speed is never computed as
  though missing frames were consecutive observations, and missing
  observations are never interpolated.
- Pixel-per-second speeds multiply the gap-aware per-frame speed by the
  caller-supplied video FPS. Bbox-normalized speeds divide displacement by
  the mean bounding-box diagonal of the two observations involved, giving a
  scale-relative, camera-agnostic per-frame rate.
- Motion values that do not exist (first observation of a track) or that are
  invalid (duplicate same-frame observation) are explicitly ``None`` with a
  note; nothing is fabricated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

from ceatc.io.tracks import TrackObservation


@dataclass(frozen=True)
class Geometry:
    cx: float
    cy: float
    width: float
    height: float
    diagonal: float
    cx_local: float  # bbox-normalized centre offset within [0, 1]
    cy_local: float


@dataclass(frozen=True)
class MotionSample:
    """One observed frame of one track, with motion relative to the previous
    observed frame of the same track."""

    track_id: int
    frame: int
    class_name: str
    confidence: float
    cx: float
    cy: float
    width: float
    height: float
    diagonal: float
    cx_local: float
    cy_local: float
    prev_frame: Optional[int]
    frame_gap: Optional[int]
    displacement_px: Optional[float]
    speed_px_per_frame: Optional[float]
    speed_px_per_second: Optional[float]
    displacement_bbox_normalized: Optional[float]
    speed_bbox_normalized_per_frame: Optional[float]
    note: str


def geometry_of(observation: TrackObservation) -> Geometry:
    """Pixel geometry and bbox-normalized centre offsets for one observation."""
    width = observation.x2 - observation.x1
    height = observation.y2 - observation.y1
    if width <= 0.0 or height <= 0.0:
        raise ValueError(
            f'non-positive box size for track {observation.track_id} frame '
            f'{observation.frame} (w={width}, h={height})')
    cx = (observation.x1 + observation.x2) / 2.0
    cy = (observation.y1 + observation.y2) / 2.0
    diagonal = math.hypot(width, height)
    return Geometry(
        cx=cx, cy=cy, width=width, height=height, diagonal=diagonal,
        cx_local=(cx - observation.x1) / width,
        cy_local=(cy - observation.y1) / height,
    )


def build_track_trajectories(observations: Sequence[TrackObservation],
                             fps: float) -> List[MotionSample]:
    """Build gap-aware motion samples for one track's observations.

    ``observations`` must belong to a single track; they are processed in
    frame-sorted order. ``fps`` must be finite and positive.
    """
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f'fps must be finite and positive (got {fps!r})')
    if not observations:
        return []
    track_ids = {o.track_id for o in observations}
    if len(track_ids) != 1:
        raise ValueError(
            f'observations span multiple track IDs: {sorted(track_ids)}')
    ordered = sorted(observations, key=lambda o: o.frame)

    samples: List[MotionSample] = []
    seen_frames = set()
    previous: Optional[TrackObservation] = None
    previous_geometry: Optional[Geometry] = None

    for observation in ordered:
        geometry = geometry_of(observation)
        note = ''
        if observation.frame in seen_frames:
            # Duplicate observation for the same track/frame: keep the row
            # visible but explicitly refuse to derive motion from it.
            note = 'duplicate-frame-observation; motion not computed'
            prev_frame = frame_gap = None
            displacement = speed_pf = speed_ps = disp_norm = speed_norm = None
        else:
            seen_frames.add(observation.frame)
            if previous is None:
                prev_frame = frame_gap = None
                displacement = speed_pf = speed_ps = None
                disp_norm = speed_norm = None
                note = 'first observation of track; no previous observation'
            else:
                prev_frame = previous.frame
                frame_gap = observation.frame - previous.frame
                displacement = math.hypot(geometry.cx - previous_geometry.cx,
                                          geometry.cy - previous_geometry.cy)
                if frame_gap <= 0:
                    raise ValueError(
                        f'non-positive frame gap {frame_gap} for track '
                        f'{observation.track_id}')
                speed_pf = displacement / frame_gap
                speed_ps = speed_pf * fps
                mean_diagonal = (geometry.diagonal + previous_geometry.diagonal) \
                    / 2.0
                if mean_diagonal <= 0.0:
                    disp_norm = speed_norm = None
                    note = 'non-positive mean bounding-box diagonal'
                else:
                    disp_norm = displacement / mean_diagonal
                    speed_norm = disp_norm / frame_gap
        samples.append(MotionSample(
            track_id=observation.track_id,
            frame=observation.frame,
            class_name=observation.class_name,
            confidence=observation.confidence,
            cx=geometry.cx, cy=geometry.cy,
            width=geometry.width, height=geometry.height,
            diagonal=geometry.diagonal,
            cx_local=geometry.cx_local, cy_local=geometry.cy_local,
            prev_frame=prev_frame, frame_gap=frame_gap,
            displacement_px=displacement,
            speed_px_per_frame=speed_pf,
            speed_px_per_second=speed_ps,
            displacement_bbox_normalized=disp_norm,
            speed_bbox_normalized_per_frame=speed_norm,
            note=note))
        if observation.frame not in seen_frames:
            seen_frames.add(observation.frame)
        if note != 'duplicate-frame-observation; motion not computed':
            previous = observation
            previous_geometry = geometry
    return samples
