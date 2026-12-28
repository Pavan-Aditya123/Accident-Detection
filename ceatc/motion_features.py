"""Gap-aware vehicle motion feature extraction for CEATC.

Converts an ordered list of ``TrajectoryPoint`` records for a single track
into a list of ``MotionStep`` records, each carrying the frame-to-frame
displacement, movement direction, speed (px/s), and acceleration (px/s²).

Key design decisions
---------------------
- **Gap awareness.** Speed is computed as ``displacement / elapsed_seconds``
  where ``elapsed_seconds = frame_gap / fps``.  ``frame_gap`` is the actual
  difference between successive *observed* frame numbers, not an assumed
  consecutive-frame step.  Measurements across gaps larger than
  ``max_gap_frames`` are marked ``None`` rather than producing misleading
  inflated speeds.
- **No interpolation.** Missing observations are never filled.  A gap larger
  than ``max_gap_frames`` simply results in ``None`` speed and direction for
  the following observed frame.
- **Direction reliability.** Direction is marked ``None`` when displacement is
  below ``min_displacement_px``.  Sub-pixel jitter does not carry a meaningful
  heading.
- **Acceleration.** Computed only between two successive valid (non-``None``)
  speed measurements.  If either adjacent speed is ``None``, or if the step
  between the two speed measurements exceeds ``max_gap_frames``, the
  acceleration is ``None``.
- **First observation.** The first ``MotionStep`` always has ``None`` for every
  motion field because there is no preceding frame to compare against.
- **Pixel-space only.** All speeds and displacements are in image-plane pixels
  and pixels per second.  They are not physical vehicle speeds and must not be
  interpreted as such.

What this module does NOT do
-----------------------------
- Does not classify accidents or assign severity.
- Does not load CSV files, datasets, or models.
- Does not write output files.
- Does not modify any input data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from ceatc.io.trajectories import TrajectoryPoint


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MotionStep:
    """Motion features for one observed frame relative to the previous one.

    Fields
    ------
    frame : int
        Frame index of this observation.
    track_id : int
        Tracker-assigned identity of the track.
    frame_gap : Optional[int]
        Number of frames between this observation and the previous one
        (``current_frame - previous_frame``).  ``None`` for the first
        observation of a track.  A value of 1 means consecutive frames
        with no missing observations between them.
    displacement_px : Optional[float]
        Euclidean distance in pixels between the previous and current
        bounding-box centre.  ``None`` for the first observation, or when
        ``frame_gap > max_gap_frames``.
    direction_deg : Optional[float]
        Movement direction in degrees, measured counter-clockwise from the
        positive x-axis (image right), range (-180, 180].  ``None`` for the
        first observation, when ``frame_gap > max_gap_frames``, or when
        ``displacement_px < min_displacement_px``.
    speed_px_per_s : Optional[float]
        Pixel displacement per second: ``displacement_px / (frame_gap / fps)``.
        ``None`` for the first observation or when ``frame_gap > max_gap_frames``.
    acceleration_px_per_s2 : Optional[float]
        Rate of speed change in pixels per second squared, estimated between
        this step and the previous valid speed measurement.  ``None`` for the
        first two observations, when either adjacent speed is ``None``, or when
        the frame gap to the previous valid speed measurement exceeds
        ``max_gap_frames``.
    """

    frame: int
    track_id: int
    frame_gap: Optional[int]
    displacement_px: Optional[float]
    direction_deg: Optional[float]
    speed_px_per_s: Optional[float]
    acceleration_px_per_s2: Optional[float]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _displacement(ax: float, ay: float, bx: float, by: float) -> float:
    """Euclidean distance between two centre points."""
    return math.hypot(bx - ax, by - ay)


def _direction(ax: float, ay: float, bx: float, by: float) -> float:
    """Movement direction in degrees, counter-clockwise from positive x-axis."""
    return math.degrees(math.atan2(by - ay, bx - ax))


def _acceleration(
    prev_speed: float,
    curr_speed: float,
    prev_frame: int,
    curr_frame: int,
    fps: float,
) -> float:
    """Acceleration in px/s² between two valid speed measurements."""
    elapsed = (curr_frame - prev_frame) / fps
    return (curr_speed - prev_speed) / elapsed


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_motion_features(
    trajectory: List[TrajectoryPoint],
    fps: float,
    max_gap_frames: int = 3,
    min_displacement_px: float = 2.0,
) -> List[MotionStep]:
    """Extract gap-aware motion features from a single-track trajectory.

    Parameters
    ----------
    trajectory :
        Ordered list of ``TrajectoryPoint`` for exactly one track, as returned
        by ``build_trajectories()`` or ``trajectory_for()``.  Points must all
        share the same ``track_id`` and be sorted by ``frame`` in strictly
        increasing order.  An empty list returns an empty list.
    fps :
        Video frame rate in frames per second.  Must be finite and strictly
        positive.
    max_gap_frames :
        Maximum permissible frame gap between two successive observations for
        motion measurements to be considered valid.  A step whose
        ``frame_gap > max_gap_frames`` produces ``None`` for displacement,
        direction, speed, and acceleration.  Must be a positive integer.
    min_displacement_px :
        Minimum centre displacement in pixels below which direction is
        considered unreliable and is set to ``None``.  Must be non-negative.

    Returns
    -------
    A list of ``MotionStep`` records in the same order as ``trajectory``.
    The first element always has ``None`` motion fields.

    Raises
    ------
    ValueError
        If ``fps`` is not finite and positive.
        If ``max_gap_frames`` is less than 1.
        If ``min_displacement_px`` is negative.
        If ``trajectory`` contains points from more than one ``track_id``.
    """
    # -- input validation --------------------------------------------------
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(
            f'fps must be finite and positive; got {fps!r}')
    if max_gap_frames < 1:
        raise ValueError(
            f'max_gap_frames must be >= 1; got {max_gap_frames!r}')
    if min_displacement_px < 0.0:
        raise ValueError(
            f'min_displacement_px must be non-negative; got '
            f'{min_displacement_px!r}')

    if not trajectory:
        return []

    track_ids = {p.track_id for p in trajectory}
    if len(track_ids) != 1:
        raise ValueError(
            f'trajectory contains {len(track_ids)} distinct track IDs '
            f'({sorted(track_ids)}); compute_motion_features() expects '
            f'exactly one')

    # -- feature computation -----------------------------------------------
    steps: List[MotionStep] = []

    # Tracks the most recently computed valid speed and the frame at which it
    # was computed, so acceleration can span across the correct elapsed time.
    prev_valid_speed: Optional[float] = None
    prev_valid_speed_frame: Optional[int] = None

    for i, point in enumerate(trajectory):
        if i == 0:
            # First observation: no preceding frame, all motion fields None.
            steps.append(MotionStep(
                frame=point.frame,
                track_id=point.track_id,
                frame_gap=None,
                displacement_px=None,
                direction_deg=None,
                speed_px_per_s=None,
                acceleration_px_per_s2=None,
            ))
            # prev_valid_speed remains None; no speed to seed acceleration.
            continue

        prev = trajectory[i - 1]
        gap = point.frame - prev.frame

        # -- displacement, direction, speed --------------------------------
        if gap > max_gap_frames:
            # Gap too large: measurements would be misleading.
            disp = None
            direction = None
            speed = None
        else:
            disp = _displacement(prev.cx, prev.cy, point.cx, point.cy)
            elapsed = gap / fps
            speed = disp / elapsed

            if disp < min_displacement_px:
                # Movement below the reliability threshold: direction is noise.
                direction = None
            else:
                direction = _direction(prev.cx, prev.cy, point.cx, point.cy)

        # -- acceleration --------------------------------------------------
        if (speed is None
                or prev_valid_speed is None
                or prev_valid_speed_frame is None):
            accel = None
        else:
            accel_gap = point.frame - prev_valid_speed_frame
            if accel_gap > max_gap_frames:
                # The elapsed time between the two speed samples spans a gap
                # that is too large to yield a reliable acceleration estimate.
                accel = None
            else:
                accel = _acceleration(
                    prev_valid_speed, speed,
                    prev_valid_speed_frame, point.frame,
                    fps,
                )

        steps.append(MotionStep(
            frame=point.frame,
            track_id=point.track_id,
            frame_gap=gap,
            displacement_px=disp,
            direction_deg=direction,
            speed_px_per_s=speed,
            acceleration_px_per_s2=accel,
        ))

        # Update the valid-speed tracker only when speed was computable.
        if speed is not None:
            prev_valid_speed = speed
            prev_valid_speed_frame = point.frame

    return steps
