"""Accident-related motion evidence extraction for CEATC.

This module extracts features from individual vehicle trajectories and from
pairs of vehicles that share a common observation window.  Feature values are
descriptive signals; this module does NOT confirm or reject accidents, assign
accident probabilities, or apply reliability thresholds.

All features are expressed in image-plane pixel units.  Pixel displacement and
pixel speed are NOT real-world vehicle distances or speeds.  Proximity and
bounding-box overlap are supporting evidence only, never proof of contact.

Feature availability
---------------------
Every feature is an ``Optional[float]``.  ``None`` means the feature could not
be computed (insufficient observations, gaps too large, etc.); it does not
mean the feature is zero or the event did not occur.

Design decisions
-----------------
- ``compute_motion_features()`` from ``ceatc.motion_features`` is reused for
  all speed and acceleration computations; motion logic is not duplicated here.
- Frame gaps larger than ``max_gap_frames`` break speed/acceleration chains in
  ``compute_motion_features``; the same threshold is applied here when deciding
  whether successive ``MotionStep`` values are comparable.
- Direction-change features use the ``direction_deg`` field from ``MotionStep``;
  if either adjacent direction is ``None`` (sub-threshold displacement or gap),
  the angular difference is ``None``.
- Normalised [0, 1] values: features that naturally live in an unbounded range
  (e.g. speed drop ratios) are expressed as fractions, clamped to [0, 1].
  Geometric overlap (IoU) is in [0, 1] by construction.
- No acceleration or direction thresholds are hard-coded.  Caller-supplied
  ``event_frame`` parameters bound the analysis windows but do not classify.

What this module does NOT do
-----------------------------
- Does not classify accidents or compute accident probability.
- Does not load datasets, CSVs, or models.
- Does not write output files or modify inputs.
- Does not interpolate missing observations.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ceatc.io.trajectories import TrajectoryPoint
from ceatc.motion_features import MotionStep, compute_motion_features


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _angular_diff(a_deg: float, b_deg: float) -> float:
    """Smallest signed angular difference b - a, in [−180, 180] degrees."""
    diff = (b_deg - a_deg + 180.0) % 360.0 - 180.0
    return diff


def _iou(ax1: float, ay1: float, ax2: float, ay2: float,
         bx1: float, by1: float, bx2: float, by2: float) -> float:
    """Intersection-over-union for two axis-aligned bounding boxes."""
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _centre_distance(p: TrajectoryPoint, q: TrajectoryPoint) -> float:
    """Pixel distance between bounding-box centres of two observations."""
    return math.hypot(p.cx - q.cx, p.cy - q.cy)


def _build_step_index(steps: List[MotionStep]) -> Dict[int, MotionStep]:
    """Map frame → MotionStep for fast lookup."""
    return {s.frame: s for s in steps}


def _valid_speeds(steps: List[MotionStep]) -> List[Tuple[int, float]]:
    """Return (frame, speed) pairs where speed_px_per_s is not None."""
    return [(s.frame, s.speed_px_per_s)
            for s in steps if s.speed_px_per_s is not None]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _mean_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None]
    return statistics.fmean(real) if real else None


def _validate_fps_and_gap(fps: float, max_gap_frames: int) -> None:
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f'fps must be finite and positive; got {fps!r}')
    if max_gap_frames < 1:
        raise ValueError(
            f'max_gap_frames must be >= 1; got {max_gap_frames!r}')


# ---------------------------------------------------------------------------
# Single-vehicle feature dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleVehicleFeatures:
    """Accident-relevant motion evidence for one vehicle track.

    All values are ``None`` when the feature cannot be computed.

    Fields
    ------
    track_id : int
        Tracker-assigned identity.
    analysis_start_frame : int
        First frame of the analysis window.
    analysis_end_frame : int
        Last frame of the analysis window (inclusive).
    observed_steps : int
        Number of MotionStep records with valid speed in the window.

    Sudden directional deviation
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    max_direction_change_deg : Optional[float]
        Largest absolute angular change between consecutive valid direction
        measurements within the window (degrees).  Requires at least two
        valid direction measurements.  ``None`` if fewer are available.
    mean_direction_change_deg : Optional[float]
        Mean absolute angular change across all consecutive valid direction
        pairs.  ``None`` if fewer than two valid direction measurements.

    Abnormal deceleration
    ~~~~~~~~~~~~~~~~~~~~~~
    max_deceleration_px_per_s2 : Optional[float]
        Most negative (largest magnitude) acceleration_px_per_s2 value in
        the window; positive means the most decelerating step.  ``None`` if
        no valid acceleration values are present.
    speed_drop_ratio : Optional[float]
        Fractional drop from the peak speed to the minimum speed within the
        window: ``(peak - minimum) / peak``, clamped to [0, 1].  1.0 means
        a full stop from peak speed; 0.0 means constant speed.  ``None`` if
        fewer than two valid speed values exist or if peak is zero.

    Post-event movement instability
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    post_event_mean_speed_px_per_s : Optional[float]
        Mean speed in the frames *after* ``event_frame`` (exclusive) up to
        ``analysis_end_frame``.  ``None`` if no valid speed measurements
        follow ``event_frame``, or if ``event_frame`` is not supplied.
    pre_event_mean_speed_px_per_s : Optional[float]
        Mean speed in the frames *before* ``event_frame`` (exclusive).
        ``None`` if no valid speed measurements precede ``event_frame``, or
        if ``event_frame`` is not supplied.
    speed_ratio_post_to_pre : Optional[float]
        ``post_event_mean_speed / pre_event_mean_speed``, clamped to [0, 1].
        Values close to 0 indicate near-complete stop after the event.
        ``None`` if either mean is unavailable or the pre-event mean is zero.

    Trajectory discontinuity
    ~~~~~~~~~~~~~~~~~~~~~~~~~~
    max_gap_frames_in_window : Optional[int]
        Largest frame gap between successive observations within the window.
        ``None`` if the window contains fewer than two observations.
    gap_frames_total : int
        Total missing frames within the window span
        (``span - observed_count``).
    continuity_ratio : Optional[float]
        ``observed_count / window_span``, in [0, 1].  ``None`` for a
        single-frame window.
    """

    track_id: int
    analysis_start_frame: int
    analysis_end_frame: int
    observed_steps: int

    # Directional deviation
    max_direction_change_deg: Optional[float]
    mean_direction_change_deg: Optional[float]

    # Deceleration
    max_deceleration_px_per_s2: Optional[float]
    speed_drop_ratio: Optional[float]

    # Post-event instability (None when event_frame not supplied)
    post_event_mean_speed_px_per_s: Optional[float]
    pre_event_mean_speed_px_per_s: Optional[float]
    speed_ratio_post_to_pre: Optional[float]

    # Trajectory discontinuity
    max_gap_frames_in_window: Optional[int]
    gap_frames_total: int
    continuity_ratio: Optional[float]


# ---------------------------------------------------------------------------
# Pairwise feature dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairFeatures:
    """Accident-relevant interaction evidence for a pair of vehicle tracks.

    Proximity and bounding-box overlap are supporting evidence only.
    None of these features confirm or deny physical contact.

    Fields
    ------
    track_id_a : int
    track_id_b : int
        Tracker IDs of the two vehicles.
    analysis_start_frame : int
    analysis_end_frame : int
        Window over which both tracks are assessed.
    common_frames : int
        Number of frames in which both tracks have an observation.

    Relative approach
    ~~~~~~~~~~~~~~~~~~
    min_centre_distance_px : Optional[float]
        Smallest centre-to-centre pixel distance across common frames.
    frame_of_min_distance : Optional[int]
        Frame at which the minimum centre distance occurred.
    approach_speed_px_per_s : Optional[float]
        Mean rate of centre-distance decrease (px/s) over the window, computed
        from the common frames only.  Positive means the vehicles were
        approaching on average; negative means they were separating.
        ``None`` if fewer than two common frames with valid distance.
    distance_at_start_px : Optional[float]
        Centre distance at the first common frame of the window.
    distance_at_end_px : Optional[float]
        Centre distance at the last common frame of the window.

    Interaction bounding-box overlap
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    max_iou : Optional[float]
        Largest bounding-box IoU across common frames, in [0, 1].
    mean_iou : Optional[float]
        Mean bounding-box IoU across common frames.
    frames_with_overlap : int
        Number of common frames where IoU > 0.

    Sudden deceleration around interaction
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    track_a_speed_drop_ratio : Optional[float]
        Speed-drop ratio for track A within the window (see
        ``SingleVehicleFeatures.speed_drop_ratio``).
    track_b_speed_drop_ratio : Optional[float]
        Speed-drop ratio for track B within the window.
    combined_speed_drop_ratio : Optional[float]
        Mean of the two speed-drop ratios, clamped to [0, 1].  ``None`` if
        both individual ratios are unavailable.

    Post-interaction movement abnormality
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    track_a_post_event_mean_speed_px_per_s : Optional[float]
    track_b_post_event_mean_speed_px_per_s : Optional[float]
        Post-event mean speeds for each track (see
        ``SingleVehicleFeatures.post_event_mean_speed_px_per_s``).
        ``None`` if ``event_frame`` is not supplied.

    Temporal interaction persistence
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    interaction_span_frames : Optional[int]
        Number of frames from the first to the last common frame where IoU > 0
        (the bbox-overlap interval span, inclusive).  ``None`` if no overlap.
    interaction_density : Optional[float]
        ``frames_with_overlap / common_frames``, in [0, 1].  Fraction of
        shared observation time during which bounding boxes overlapped.
        ``None`` if no common frames.
    """

    track_id_a: int
    track_id_b: int
    analysis_start_frame: int
    analysis_end_frame: int
    common_frames: int

    # Relative approach
    min_centre_distance_px: Optional[float]
    frame_of_min_distance: Optional[int]
    approach_speed_px_per_s: Optional[float]
    distance_at_start_px: Optional[float]
    distance_at_end_px: Optional[float]

    # Bbox overlap
    max_iou: Optional[float]
    mean_iou: Optional[float]
    frames_with_overlap: int

    # Deceleration
    track_a_speed_drop_ratio: Optional[float]
    track_b_speed_drop_ratio: Optional[float]
    combined_speed_drop_ratio: Optional[float]

    # Post-interaction movement (None when event_frame not supplied)
    track_a_post_event_mean_speed_px_per_s: Optional[float]
    track_b_post_event_mean_speed_px_per_s: Optional[float]

    # Temporal persistence
    interaction_span_frames: Optional[int]
    interaction_density: Optional[float]


# ---------------------------------------------------------------------------
# Single-vehicle extraction helpers
# ---------------------------------------------------------------------------


def _direction_changes(steps: List[MotionStep]) -> List[float]:
    """Absolute angular changes between consecutive valid direction values."""
    dirs = [(s.frame, s.direction_deg)
            for s in steps if s.direction_deg is not None]
    return [abs(_angular_diff(dirs[i][1], dirs[i + 1][1]))
            for i in range(len(dirs) - 1)]


def _speed_drop_ratio(steps: List[MotionStep]) -> Optional[float]:
    """(peak - min) / peak for valid speed values; None if insufficient data."""
    speeds = [s.speed_px_per_s for s in steps
              if s.speed_px_per_s is not None]
    if len(speeds) < 2:
        return None
    peak = max(speeds)
    if peak <= 0.0:
        return None
    return _clamp01((peak - min(speeds)) / peak)


def _max_deceleration(steps: List[MotionStep]) -> Optional[float]:
    """Most negative acceleration (largest deceleration magnitude) or None."""
    accels = [s.acceleration_px_per_s2 for s in steps
              if s.acceleration_px_per_s2 is not None]
    if not accels:
        return None
    # Most negative = highest deceleration; return as positive magnitude.
    return -min(accels)


def _window_steps(steps: List[MotionStep],
                  start: int, end: int) -> List[MotionStep]:
    return [s for s in steps if start <= s.frame <= end]


def _gap_stats(frames: List[int],
               start: int, end: int) -> Tuple[Optional[int], int, Optional[float]]:
    """Return (max_gap, total_gap_frames, continuity_ratio) for a frame list."""
    span = end - start + 1
    observed = len(frames)
    total_gap = span - observed
    if observed < 2:
        return None, total_gap, (None if span <= 1 else observed / span)
    steps = [b - a for a, b in zip(sorted(frames), sorted(frames)[1:])]
    max_gap = max(steps) - 1  # consecutive missing frames
    cont = observed / span if span > 1 else None
    return max_gap, total_gap, cont


def _post_pre_speeds(steps: List[MotionStep],
                     event_frame: int) -> Tuple[Optional[float], Optional[float]]:
    post = [s.speed_px_per_s for s in steps
            if s.frame > event_frame and s.speed_px_per_s is not None]
    pre = [s.speed_px_per_s for s in steps
           if s.frame < event_frame and s.speed_px_per_s is not None]
    return (_mean_or_none(post) if post else None,
            _mean_or_none(pre) if pre else None)


# ---------------------------------------------------------------------------
# Public: single-vehicle
# ---------------------------------------------------------------------------


def extract_single_vehicle_features(
    trajectory: List[TrajectoryPoint],
    fps: float,
    *,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
    event_frame: Optional[int] = None,
    max_gap_frames: int = 3,
    min_displacement_px: float = 2.0,
) -> SingleVehicleFeatures:
    """Extract accident-relevant motion evidence for a single vehicle track.

    Parameters
    ----------
    trajectory :
        Frame-sorted ``TrajectoryPoint`` list for exactly one track.
    fps :
        Video frame rate in frames per second; must be finite and positive.
    window_start :
        First frame of the analysis window (inclusive).  Defaults to the
        first frame in the trajectory.
    window_end :
        Last frame of the analysis window (inclusive).  Defaults to the
        last frame in the trajectory.
    event_frame :
        Optional reference frame dividing pre- and post-event regions for
        instability features.  When ``None``, pre/post speed features are
        ``None``.  It is the caller's responsibility to supply a meaningful
        reference; this function does not define what an "event" is.
    max_gap_frames :
        Passed to ``compute_motion_features``; steps spanning larger gaps
        produce ``None`` motion values.
    min_displacement_px :
        Passed to ``compute_motion_features``; direction is ``None`` below
        this threshold.

    Returns
    -------
    A ``SingleVehicleFeatures`` record.  Every feature is ``None`` when
    insufficient data are available; this is not equivalent to a zero value.

    Raises
    ------
    ValueError
        If ``fps`` is invalid, ``max_gap_frames < 1``,
        ``min_displacement_px < 0``, or the trajectory spans multiple tracks.
    """
    _validate_fps_and_gap(fps, max_gap_frames)

    if not trajectory:
        raise ValueError('trajectory is empty')

    track_ids = {p.track_id for p in trajectory}
    if len(track_ids) != 1:
        raise ValueError(
            f'trajectory contains {len(track_ids)} track IDs '
            f'({sorted(track_ids)}); expected exactly one')

    track_id = trajectory[0].track_id
    all_frames = [p.frame for p in trajectory]
    win_start = window_start if window_start is not None else min(all_frames)
    win_end = window_end if window_end is not None else max(all_frames)
    if win_end < win_start:
        raise ValueError(
            f'window_end ({win_end}) must be >= window_start ({win_start})')

    steps = compute_motion_features(
        trajectory, fps,
        max_gap_frames=max_gap_frames,
        min_displacement_px=min_displacement_px,
    )
    win_steps = _window_steps(steps, win_start, win_end)

    # Direction changes
    dir_changes = _direction_changes(win_steps)
    max_dir = max(dir_changes) if dir_changes else None
    mean_dir = statistics.fmean(dir_changes) if dir_changes else None

    # Deceleration
    max_decel = _max_deceleration(win_steps)
    speed_drop = _speed_drop_ratio(win_steps)

    # Pre/post event speeds
    if event_frame is not None:
        post_spd, pre_spd = _post_pre_speeds(win_steps, event_frame)
        if pre_spd is not None and pre_spd > 0.0 and post_spd is not None:
            ratio = _clamp01(post_spd / pre_spd)
        else:
            ratio = None
    else:
        post_spd = pre_spd = ratio = None

    # Gap stats
    obs_frames = [s.frame for s in win_steps]
    max_gap_w, total_gap, cont = _gap_stats(obs_frames, win_start, win_end)

    return SingleVehicleFeatures(
        track_id=track_id,
        analysis_start_frame=win_start,
        analysis_end_frame=win_end,
        observed_steps=len(win_steps),
        max_direction_change_deg=max_dir,
        mean_direction_change_deg=mean_dir,
        max_deceleration_px_per_s2=max_decel,
        speed_drop_ratio=speed_drop,
        post_event_mean_speed_px_per_s=post_spd,
        pre_event_mean_speed_px_per_s=pre_spd,
        speed_ratio_post_to_pre=ratio,
        max_gap_frames_in_window=max_gap_w,
        gap_frames_total=total_gap,
        continuity_ratio=cont,
    )


# ---------------------------------------------------------------------------
# Public: vehicle pair
# ---------------------------------------------------------------------------


def extract_pair_features(
    trajectory_a: List[TrajectoryPoint],
    trajectory_b: List[TrajectoryPoint],
    fps: float,
    *,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
    event_frame: Optional[int] = None,
    max_gap_frames: int = 3,
    min_displacement_px: float = 2.0,
) -> PairFeatures:
    """Extract accident-relevant interaction evidence for a pair of tracks.

    The two trajectories must each belong to exactly one track, and those
    track IDs must differ.  Pairwise features are computed only over frames
    where both tracks have an observation (common frames).

    Parameters
    ----------
    trajectory_a, trajectory_b :
        Frame-sorted ``TrajectoryPoint`` lists for two distinct tracks.
    fps :
        Video frame rate; must be finite and positive.
    window_start, window_end :
        Analysis window (inclusive).  Defaults to the union of both
        trajectories' frame extents.
    event_frame :
        Optional reference frame for pre/post speed splitting.  When
        ``None``, post-event speed fields are ``None``.
    max_gap_frames, min_displacement_px :
        Forwarded to ``compute_motion_features``.

    Returns
    -------
    A ``PairFeatures`` record.  Every feature is ``None`` when insufficient
    data are available.

    Raises
    ------
    ValueError
        For invalid fps/parameters, single- or multi-ID trajectories, or
        both trajectories belonging to the same track.
    """
    _validate_fps_and_gap(fps, max_gap_frames)

    for label, traj in (('trajectory_a', trajectory_a),
                        ('trajectory_b', trajectory_b)):
        if not traj:
            raise ValueError(f'{label} is empty')
        ids = {p.track_id for p in traj}
        if len(ids) != 1:
            raise ValueError(
                f'{label} spans {len(ids)} track IDs ({sorted(ids)}); '
                f'expected exactly one')

    tid_a = trajectory_a[0].track_id
    tid_b = trajectory_b[0].track_id
    if tid_a == tid_b:
        raise ValueError(
            f'both trajectories belong to the same track ID ({tid_a}); '
            f'pair features require two distinct tracks')

    all_frames_a = {p.frame for p in trajectory_a}
    all_frames_b = {p.frame for p in trajectory_b}

    frames_a = sorted(all_frames_a)
    frames_b = sorted(all_frames_b)
    win_start = window_start if window_start is not None else min(
        frames_a[0], frames_b[0])
    win_end = window_end if window_end is not None else max(
        frames_a[-1], frames_b[-1])
    if win_end < win_start:
        raise ValueError(
            f'window_end ({win_end}) must be >= window_start ({win_start})')

    # Index both trajectories by frame for O(1) lookup
    idx_a: Dict[int, TrajectoryPoint] = {
        p.frame: p for p in trajectory_a
        if win_start <= p.frame <= win_end}
    idx_b: Dict[int, TrajectoryPoint] = {
        p.frame: p for p in trajectory_b
        if win_start <= p.frame <= win_end}

    common = sorted(set(idx_a) & set(idx_b))
    n_common = len(common)

    # -- proximity and overlap over common frames --------------------------
    if common:
        distances = {f: _centre_distance(idx_a[f], idx_b[f]) for f in common}
        ious = {f: _iou(idx_a[f].x1, idx_a[f].y1, idx_a[f].x2, idx_a[f].y2,
                        idx_b[f].x1, idx_b[f].y1, idx_b[f].x2, idx_b[f].y2)
                for f in common}

        frame_min_dist = min(distances, key=distances.get)
        min_dist = distances[frame_min_dist]
        dist_start = distances[common[0]]
        dist_end = distances[common[-1]]

        if len(common) >= 2:
            elapsed = (common[-1] - common[0]) / fps
            if elapsed > 0.0:
                # Positive = approaching (distance decreasing).
                approach_speed: Optional[float] = (
                    (dist_start - dist_end) / elapsed)
            else:
                approach_speed = None
        else:
            approach_speed = None

        iou_values = list(ious.values())
        max_iou: Optional[float] = max(iou_values)
        mean_iou: Optional[float] = statistics.fmean(iou_values)
        frames_with_overlap = sum(1 for v in iou_values if v > 0.0)

        # Interaction persistence: span of frames where IoU > 0
        overlap_frames = [f for f in common if ious[f] > 0.0]
        if overlap_frames:
            span_first = overlap_frames[0]
            span_last = overlap_frames[-1]
            interaction_span: Optional[int] = span_last - span_first + 1
        else:
            interaction_span = None
        interaction_density: Optional[float] = (
            frames_with_overlap / n_common if n_common > 0 else None)
    else:
        (min_dist, frame_min_dist, approach_speed,
         dist_start, dist_end) = None, None, None, None, None
        max_iou = mean_iou = None
        frames_with_overlap = 0
        interaction_span = None
        interaction_density = None

    # -- per-track deceleration and post-event speed -----------------------
    def _speed_drop_in_window(traj: List[TrajectoryPoint]) -> Optional[float]:
        win_traj = [p for p in traj if win_start <= p.frame <= win_end]
        if not win_traj:
            return None
        s = compute_motion_features(win_traj, fps,
                                    max_gap_frames=max_gap_frames,
                                    min_displacement_px=min_displacement_px)
        return _speed_drop_ratio(s)

    def _post_event_speed(traj: List[TrajectoryPoint]) -> Optional[float]:
        if event_frame is None:
            return None
        win_traj = [p for p in traj if win_start <= p.frame <= win_end]
        if not win_traj:
            return None
        s = compute_motion_features(win_traj, fps,
                                    max_gap_frames=max_gap_frames,
                                    min_displacement_px=min_displacement_px)
        post_spd, _ = _post_pre_speeds(s, event_frame)
        return post_spd

    drop_a = _speed_drop_in_window(trajectory_a)
    drop_b = _speed_drop_in_window(trajectory_b)
    combined_drop = _mean_or_none([drop_a, drop_b])
    if combined_drop is not None:
        combined_drop = _clamp01(combined_drop)

    post_a = _post_event_speed(trajectory_a)
    post_b = _post_event_speed(trajectory_b)

    return PairFeatures(
        track_id_a=tid_a,
        track_id_b=tid_b,
        analysis_start_frame=win_start,
        analysis_end_frame=win_end,
        common_frames=n_common,
        min_centre_distance_px=min_dist,
        frame_of_min_distance=frame_min_dist,
        approach_speed_px_per_s=approach_speed,
        distance_at_start_px=dist_start,
        distance_at_end_px=dist_end,
        max_iou=max_iou,
        mean_iou=mean_iou,
        frames_with_overlap=frames_with_overlap,
        track_a_speed_drop_ratio=drop_a,
        track_b_speed_drop_ratio=drop_b,
        combined_speed_drop_ratio=combined_drop,
        track_a_post_event_mean_speed_px_per_s=post_a,
        track_b_post_event_mean_speed_px_per_s=post_b,
        interaction_span_frames=interaction_span,
        interaction_density=interaction_density,
    )
