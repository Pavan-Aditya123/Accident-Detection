"""Preprocessing, gap-aware smoothing, normalization, and reliability gating.

Reuses existing CEATC read-only layers without duplicating CSV parsing,
basic motion calculation, or reliability scoring:
- ``ceatc.io.trajectories.TrajectoryPoint``
- ``ceatc.motion_features.compute_motion_features`` / ``MotionStep``
- ``ceatc.track_quality.assess_track`` / ``ReliabilityResult``

Missing observations are never interpolated. Frame gaps exceeding
``max_gap_frames`` remain ``None`` throughout normalization and smoothing.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ceatc.io.trajectories import TrajectoryPoint
from ceatc.motion_features import MotionStep, compute_motion_features
from ceatc.track_quality import ReliabilityResult, assess_track

from trajectory_detection.config import TrackQualityConfig, WindowConfig


# ---------------------------------------------------------------------------
# Normalized data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedStep:
    """Per-observation kinematic step combining raw pixel and normalized units."""

    frame: int
    track_id: int
    frame_gap: Optional[int]
    diag_px: float

    # Raw pixel-space values from ceatc.motion_features.MotionStep
    displacement_px: Optional[float]
    direction_deg: Optional[float]
    speed_px_per_s: Optional[float]
    acceleration_px_per_s2: Optional[float]

    # Scale-normalized values (bbox-diagonal units; None when raw is None)
    speed_norm: Optional[float]          # body-lengths / s
    speed_norm_smooth: Optional[float]   # rolling median of valid speed_norm
    accel_norm: Optional[float]          # body-lengths / s^2 (from smoothed speed)


@dataclass(frozen=True)
class NormalizedTrack:
    """Validated track enriched with gap-aware normalized motion steps."""

    track_id: int
    points: List[TrajectoryPoint]
    steps: List[NormalizedStep]
    points_by_frame: Dict[int, TrajectoryPoint]
    steps_by_frame: Dict[int, NormalizedStep]
    global_reliability: ReliabilityResult
    median_diag_px: float

    @property
    def first_frame(self) -> int:
        return self.points[0].frame

    @property
    def last_frame(self) -> int:
        return self.points[-1].frame


# ---------------------------------------------------------------------------
# Small numeric helpers (shared across detector modules)
# ---------------------------------------------------------------------------


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def angular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Smallest signed angular difference b - a, in [-180, 180] degrees."""
    return (b_deg - a_deg + 180.0) % 360.0 - 180.0


def bbox_diag(point: TrajectoryPoint) -> float:
    """Euclidean bounding-box diagonal in pixels."""
    return math.hypot(point.width, point.height)


def bbox_iou(a: TrajectoryPoint, b: TrajectoryPoint) -> float:
    """Axis-aligned bounding-box IoU in [0, 1]."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def centre_distance_px(a: TrajectoryPoint, b: TrajectoryPoint) -> float:
    """Image-plane Euclidean distance between two bounding-box centres."""
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def median_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None and math.isfinite(v)]
    return statistics.median(real) if real else None


def mean_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None and math.isfinite(v)]
    return statistics.fmean(real) if real else None


def gap_aware_rolling_median(
    frames: Sequence[int],
    values: Sequence[Optional[float]],
    window: int,
    max_gap_frames: int,
) -> List[Optional[float]]:
    """Compute a centered rolling median without bridging large frame gaps.

    A sample at index ``i`` with value ``None`` always produces ``None``.
    Only neighboring valid samples within the contiguous segment (successive
    frame difference <= ``max_gap_frames``) contribute to the median.
    """
    n = len(values)
    if n == 0:
        return []
    win = max(1, int(window))
    if win % 2 == 0:
        win += 1
    half = win // 2

    smoothed: List[Optional[float]] = [None] * n
    for i in range(n):
        if values[i] is None:
            continue
        bucket: List[float] = [values[i]]  # type: ignore[list-item]

        # Expand backward only while frame gaps stay within max_gap_frames.
        prev_f = frames[i]
        for j in range(i - 1, max(-1, i - half - 1), -1):
            if prev_f - frames[j] > max_gap_frames or values[j] is None:
                break
            bucket.append(values[j])  # type: ignore[arg-type]
            prev_f = frames[j]

        # Expand forward only while frame gaps stay within max_gap_frames.
        next_f = frames[i]
        for j in range(i + 1, min(n, i + half + 1)):
            if frames[j] - next_f > max_gap_frames or values[j] is None:
                break
            bucket.append(values[j])  # type: ignore[arg-type]
            next_f = frames[j]

        smoothed[i] = statistics.median(bucket)
    return smoothed


def window_frames(
    anchor_frame: int,
    fps: float,
    window_cfg: WindowConfig,
) -> Tuple[int, int, int, int, int, int]:
    """Convert FPS-relative window durations into inclusive frame boundaries.

    Returns ``(pre_start, pre_end, hit_start, hit_end, post_start, post_end)``.
    """
    pre_len = max(1, round(window_cfg.pre_window_s * fps))
    hit_half = max(1, round(window_cfg.impact_half_window_s * fps))
    post_len = max(1, round(window_cfg.post_window_s * fps))
    return (
        anchor_frame - pre_len,
        anchor_frame - 1,
        anchor_frame - hit_half,
        anchor_frame + hit_half,
        anchor_frame + 1,
        anchor_frame + post_len,
    )


def min_required_frames(count_floor: int, seconds: float, fps: float) -> int:
    """Return max(count_floor, round(seconds * fps))."""
    return max(count_floor, round(seconds * fps))


# ---------------------------------------------------------------------------
# Track preprocessing & reliability gating
# ---------------------------------------------------------------------------


def build_normalized_track(
    trajectory: List[TrajectoryPoint],
    fps: float,
    window_cfg: WindowConfig,
    *,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
) -> NormalizedTrack:
    """Convert a single-track TrajectoryPoint list into a NormalizedTrack."""
    if not trajectory:
        raise ValueError("trajectory is empty")

    ordered = sorted(trajectory, key=lambda p: p.frame)
    track_id = ordered[0].track_id

    raw_steps: List[MotionStep] = compute_motion_features(
        ordered,
        fps,
        max_gap_frames=window_cfg.max_gap_frames,
        min_displacement_px=window_cfg.min_displacement_px,
    )

    diags = [bbox_diag(p) for p in ordered]
    valid_diags = [d for d in diags if d > 0.0]
    median_diag = statistics.median(valid_diags) if valid_diags else 0.0

    # Normalize speeds by per-frame bbox diagonal (fall back to track median).
    frames = [p.frame for p in ordered]
    raw_speed_norms: List[Optional[float]] = []
    for diag, step in zip(diags, raw_steps):
        scale = diag if diag > 0.0 else median_diag
        if step.speed_px_per_s is None or scale <= 0.0:
            raw_speed_norms.append(None)
        else:
            raw_speed_norms.append(step.speed_px_per_s / scale)

    smooth_speed_norms = gap_aware_rolling_median(
        frames,
        raw_speed_norms,
        window=window_cfg.smoothing_window,
        max_gap_frames=window_cfg.max_gap_frames,
    )

    # Derive gap-aware normalized acceleration from smoothed normalized speed.
    accel_norms: List[Optional[float]] = [None] * len(ordered)
    prev_valid_idx: Optional[int] = None
    for i in range(len(ordered)):
        spd = smooth_speed_norms[i]
        if spd is None:
            continue
        if prev_valid_idx is not None:
            gap = frames[i] - frames[prev_valid_idx]
            if 0 < gap <= window_cfg.max_gap_frames:
                elapsed = gap / fps
                accel_norms[i] = (spd - smooth_speed_norms[prev_valid_idx]) / elapsed  # type: ignore[operator]
        prev_valid_idx = i

    steps: List[NormalizedStep] = []
    for point, diag, raw, s_norm, s_smooth, a_norm in zip(
        ordered, diags, raw_steps, raw_speed_norms, smooth_speed_norms, accel_norms
    ):
        steps.append(
            NormalizedStep(
                frame=point.frame,
                track_id=track_id,
                frame_gap=raw.frame_gap,
                diag_px=diag,
                displacement_px=raw.displacement_px,
                direction_deg=raw.direction_deg,
                speed_px_per_s=raw.speed_px_per_s,
                acceleration_px_per_s2=raw.acceleration_px_per_s2,
                speed_norm=s_norm,
                speed_norm_smooth=s_smooth,
                accel_norm=a_norm,
            )
        )

    global_rel = assess_track(
        ordered, window_start=window_start, window_end=window_end
    )

    return NormalizedTrack(
        track_id=track_id,
        points=ordered,
        steps=steps,
        points_by_frame={p.frame: p for p in ordered},
        steps_by_frame={s.frame: s for s in steps},
        global_reliability=global_rel,
        median_diag_px=median_diag,
    )


def passes_global_track_gate(
    track: NormalizedTrack,
    fps: float,
    quality_cfg: TrackQualityConfig,
) -> Tuple[bool, str]:
    """Filter out brief or fragmented ByteTrack segments before scoring."""
    min_obs = min_required_frames(
        quality_cfg.min_track_frames, quality_cfg.min_track_seconds, fps
    )
    rel = track.global_reliability

    if rel.observed_in_window < min_obs:
        return (
            False,
            f"track too short ({rel.observed_in_window} < {min_obs} frames)",
        )
    if track.median_diag_px <= 0.0:
        return False, "degenerate bounding-box scale"

    score = rel.combined_score
    if score is None or score < quality_cfg.min_global_reliability:
        return (
            False,
            f"global reliability too low "
            f"({score if score is not None else 'None'} < {quality_cfg.min_global_reliability})",
        )

    cont = rel.indicators.track_continuity
    if cont is None or cont < quality_cfg.min_global_continuity:
        return (
            False,
            f"global continuity too low "
            f"({cont if cont is not None else 'None'} < {quality_cfg.min_global_continuity})",
        )

    return True, "ok"


def assess_local_reliability(
    track: NormalizedTrack,
    start_frame: int,
    end_frame: int,
    quality_cfg: TrackQualityConfig,
) -> Tuple[ReliabilityResult, bool, str]:
    """Re-evaluate reliability specifically inside the event analysis window."""
    local_rel = assess_track(
        track.points, window_start=start_frame, window_end=end_frame
    )

    score = local_rel.combined_score
    if score is None or score < quality_cfg.min_local_reliability:
        return (
            local_rel,
            False,
            f"local reliability too low on track {track.track_id} "
            f"({f'{score:.2f}' if score is not None else 'None'} < {quality_cfg.min_local_reliability})",
        )

    cont = local_rel.indicators.track_continuity
    if cont is None or cont < quality_cfg.min_local_continuity:
        return (
            local_rel,
            False,
            f"local continuity too low on track {track.track_id} "
            f"({f'{cont:.2f}' if cont is not None else 'None'} < {quality_cfg.min_local_continuity})",
        )

    max_gap = local_rel.max_gap_in_window
    if max_gap is not None and max_gap > quality_cfg.max_local_gap_frames:
        return (
            local_rel,
            False,
            f"frame gap {max_gap} exceeds max {quality_cfg.max_local_gap_frames} "
            f"in event window on track {track.track_id}",
        )

    return local_rel, True, "ok"


def max_heading_change_in_window(
    steps: Sequence[NormalizedStep],
    start_frame: int,
    end_frame: int,
    min_speed_norm: float,
    max_gap_frames: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(max_abs_change_deg, mean_abs_change_deg)`` in [start, end].

    Only consecutive valid direction measurements where both steps are moving
    above ``min_speed_norm`` and separated by ``<= max_gap_frames`` are compared,
    so stationary box jitter never creates fake heading jumps.
    """
    valid = [
        s
        for s in steps
        if start_frame <= s.frame <= end_frame
        and s.direction_deg is not None
        and s.speed_norm_smooth is not None
        and s.speed_norm_smooth >= min_speed_norm
    ]
    if len(valid) < 2:
        return None, None

    changes: List[float] = []
    for prev_s, curr_s in zip(valid, valid[1:]):
        if curr_s.frame - prev_s.frame > max_gap_frames:
            continue
        changes.append(abs(angular_diff_deg(prev_s.direction_deg, curr_s.direction_deg)))  # type: ignore[arg-type]

    if not changes:
        return None, None
    return max(changes), statistics.fmean(changes)


def compute_persistence_stats(
    steps: Sequence[NormalizedStep],
    post_start: int,
    post_end: int,
    pre_med_speed_norm: Optional[float],
    abnormal_speed_ratio: float,
    fps: float,
) -> Tuple[int, int, Optional[float], Optional[float]]:
    """Measure sustained abnormal slowing in the post-event window.

    Returns ``(abnormal_frames, total_valid_post_frames, abnormal_ratio, abnormal_duration_s)``.
    """
    post_valid = [
        s
        for s in steps
        if post_start <= s.frame <= post_end and s.speed_norm_smooth is not None
    ]
    total = len(post_valid)
    if total == 0 or pre_med_speed_norm is None or pre_med_speed_norm <= 0.0:
        return 0, total, None, None

    threshold = pre_med_speed_norm * abnormal_speed_ratio
    abnormal = sum(1 for s in post_valid if s.speed_norm_smooth <= threshold)  # type: ignore[operator]
    ratio = abnormal / total
    duration_s = abnormal / fps
    return abnormal, total, ratio, duration_s
