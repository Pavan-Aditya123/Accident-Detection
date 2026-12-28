"""Multi-vehicle suspicious interaction detection and normalized features.

Spatial proximity and bbox IoU are used **only** for cheap candidate pair
selection and as optional supporting evidence; they are never treated as
primary accident evidence. Primary signals are active closing approach,
pre- vs. post-event speed drop, deceleration spike, heading deflection, and
sustained post-interaction motion abnormality around an automatically detected
anchor frame ``t0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ceatc.track_quality import ReliabilityResult

from trajectory_detection.config import (
    PairDetectionConfig,
    TrackQualityConfig,
    WindowConfig,
)
from trajectory_detection.preprocessing import (
    NormalizedTrack,
    angular_diff_deg,
    assess_local_reliability,
    bbox_iou,
    centre_distance_px,
    clamp01,
    compute_persistence_stats,
    gap_aware_rolling_median,
    max_heading_change_in_window,
    mean_or_none,
    median_or_none,
    min_required_frames,
    window_frames,
)


@dataclass(frozen=True)
class PairInteractionEvent:
    """Normalized kinematic + supporting geometric evidence for a vehicle pair."""

    track_id_a: int
    track_id_b: int
    anchor_frame: int
    analysis_start_frame: int
    analysis_end_frame: int
    common_frames: int

    # Sample counts (for strict pre-/post-event sufficiency verification)
    pre_samples_a: int
    post_samples_a: int
    pre_samples_b: int
    post_samples_b: int

    # Local window reliability around anchor_frame
    local_reliability_a: ReliabilityResult
    local_reliability_b: ReliabilityResult
    local_reliable_a: bool
    local_reliable_b: bool
    local_reliability_note: str
    class_change_warning: bool

    # Relative approach & closing kinematics
    closing_rate_norm: Optional[float]          # body-lengths/s (>0 approaching)
    approach_speed_px_per_s: Optional[float]    # raw px/s (for reporting adapter)
    distance_at_start_px: Optional[float]
    distance_at_end_px: Optional[float]

    # Spatial geometry (SUPPORTING EVIDENCE ONLY)
    min_d_norm: Optional[float]
    min_centre_distance_px: Optional[float]
    frame_of_min_distance: Optional[int]
    max_iou: Optional[float]
    mean_iou: Optional[float]
    frames_with_overlap: int
    interaction_span_frames: Optional[int]
    interaction_density: Optional[float]

    # Speed drop (pre-event median vs. post-event median)
    pre_med_speed_norm_a: Optional[float]
    post_med_speed_norm_a: Optional[float]
    pre_med_speed_norm_b: Optional[float]
    post_med_speed_norm_b: Optional[float]
    speed_drop_a: Optional[float]
    speed_drop_b: Optional[float]
    combined_speed_drop: Optional[float]
    post_speed_ratio_a: Optional[float]
    post_speed_ratio_b: Optional[float]

    # Raw px/s post-event means (for xai_report / PairFeatures adapter)
    post_mean_speed_px_a: Optional[float]
    post_mean_speed_px_b: Optional[float]

    # Deceleration around anchor window
    max_decel_norm_a: Optional[float]
    max_decel_norm_b: Optional[float]
    max_decel_norm: Optional[float]
    max_decel_px_per_s2_a: Optional[float]
    max_decel_px_per_s2_b: Optional[float]

    # Heading deflection around anchor window
    max_heading_change_deg_a: Optional[float]
    max_heading_change_deg_b: Optional[float]
    max_heading_change_deg: Optional[float]

    # Post-interaction persistence (for the most affected track & pair summary)
    abnormal_post_frames_a: int
    abnormal_post_frames_b: int
    post_abnormal_ratio_a: Optional[float]
    post_abnormal_ratio_b: Optional[float]
    post_abnormal_duration_s_a: Optional[float]
    post_abnormal_duration_s_b: Optional[float]
    best_post_abnormal_frames: int
    best_post_abnormal_ratio: Optional[float]
    best_post_abnormal_duration_s: Optional[float]

    # Optional positive acceleration peaks (supports rear-ended / pushed vehicles)
    max_accel_norm_a: Optional[float] = None
    max_accel_norm_b: Optional[float] = None

    # Local impact-window spatial stats ([anchor - W_hit, anchor + W_hit])
    impact_min_d_norm: Optional[float] = None
    impact_max_iou: Optional[float] = None
    impact_frames_with_overlap: int = 0
    impact_common_frames: int = 0
    anchor_selection_score: Optional[float] = None


def find_suspicious_pairs(
    tracks: Dict[int, NormalizedTrack],
    fps: float,
    pair_cfg: PairDetectionConfig,
) -> List[Tuple[int, int]]:
    """Select pairs with sufficient temporal overlap and loose spatial proximity."""
    min_common = min_required_frames(
        pair_cfg.min_common_frames, pair_cfg.min_common_seconds, fps
    )
    track_ids = sorted(tracks.keys())
    selected: List[Tuple[int, int]] = []

    for i, tid_a in enumerate(track_ids):
        track_a = tracks[tid_a]
        frames_a = set(track_a.points_by_frame.keys())
        for tid_b in track_ids[i + 1 :]:
            track_b = tracks[tid_b]
            common = sorted(frames_a & set(track_b.points_by_frame.keys()))
            if len(common) < min_common:
                continue

            is_suspicious = False
            for f in common:
                pt_a = track_a.points_by_frame[f]
                pt_b = track_b.points_by_frame[f]
                if bbox_iou(pt_a, pt_b) > 0.0:
                    is_suspicious = True
                    break
                scale = 0.5 * (
                    track_a.steps_by_frame[f].diag_px
                    + track_b.steps_by_frame[f].diag_px
                )
                if scale <= 0.0:
                    scale = 0.5 * (track_a.median_diag_px + track_b.median_diag_px)
                if scale > 0.0:
                    d_norm = centre_distance_px(pt_a, pt_b) / scale
                    if d_norm <= pair_cfg.max_pair_d_norm:
                        is_suspicious = True
                        break

            if is_suspicious:
                selected.append((tid_a, tid_b))

    return selected


def _track_window_metrics(
    track: NormalizedTrack,
    pre_start: int,
    pre_end: int,
    hit_start: int,
    hit_end: int,
    post_start: int,
    post_end: int,
    fps: float,
    window_cfg: WindowConfig,
    pair_cfg: PairDetectionConfig,
) -> Dict[str, object]:
    pre_norm_speeds = [
        s.speed_norm_smooth
        for s in track.steps
        if pre_start <= s.frame <= pre_end and s.speed_norm_smooth is not None
    ]
    post_norm_speeds = [
        s.speed_norm_smooth
        for s in track.steps
        if post_start <= s.frame <= post_end and s.speed_norm_smooth is not None
    ]
    post_px_speeds = [
        s.speed_px_per_s
        for s in track.steps
        if post_start <= s.frame <= post_end and s.speed_px_per_s is not None
    ]

    pre_med = median_or_none(pre_norm_speeds)
    post_med = median_or_none(post_norm_speeds)
    post_px_mean = mean_or_none(post_px_speeds)

    if pre_med is not None and pre_med > 0.0 and post_med is not None:
        speed_drop: Optional[float] = clamp01((pre_med - post_med) / pre_med)
        post_ratio: Optional[float] = clamp01(post_med / pre_med)
    else:
        speed_drop = None
        post_ratio = None

    hit_accels_norm = [
        s.accel_norm
        for s in track.steps
        if hit_start <= s.frame <= hit_end and s.accel_norm is not None
    ]
    max_decel_norm = max(0.0, -min(hit_accels_norm)) if hit_accels_norm else None
    max_accel_norm = max(0.0, max(hit_accels_norm)) if hit_accels_norm else None

    hit_accels_px = [
        s.acceleration_px_per_s2
        for s in track.steps
        if hit_start <= s.frame <= hit_end and s.acceleration_px_per_s2 is not None
    ]
    max_decel_px = max(0.0, -min(hit_accels_px)) if hit_accels_px else None

    max_head, _ = max_heading_change_in_window(
        track.steps,
        hit_start,
        hit_end,
        min_speed_norm=pair_cfg.min_moving_speed_norm,
        max_gap_frames=window_cfg.max_gap_frames,
    )

    abn_frames, _, abn_ratio, abn_dur_s = compute_persistence_stats(
        track.steps,
        post_start,
        post_end,
        pre_med,
        pair_cfg.abnormal_speed_ratio,
        fps,
    )

    return {
        "pre_samples": len(pre_norm_speeds),
        "post_samples": len(post_norm_speeds),
        "pre_med": pre_med,
        "post_med": post_med,
        "post_px_mean": post_px_mean,
        "speed_drop": speed_drop,
        "post_ratio": post_ratio,
        "max_decel_norm": max_decel_norm,
        "max_accel_norm": max_accel_norm,
        "max_decel_px": max_decel_px,
        "max_head": max_head,
        "abn_frames": abn_frames,
        "abn_ratio": abn_ratio,
        "abn_dur_s": abn_dur_s,
    }


def _track_disruption_by_frame(
    track: NormalizedTrack,
    window_cfg: WindowConfig,
    pair_cfg: PairDetectionConfig,
) -> Dict[int, float]:
    """Per-frame instantaneous kinematic disruption in [0, 1] for anchor scoring.

    Combines normalized deceleration, positive acceleration (e.g. a vehicle
    jolted/pushed in a rear-end collision), and moving heading deflection (e.g.
    sideswipe or angled impact) using the track's true observation sequence.
    """
    scores: Dict[int, float] = {}
    steps = track.steps
    for i, step in enumerate(steps):
        decel_s = (
            clamp01((-step.accel_norm) / pair_cfg.decel_full_scale_norm)
            if step.accel_norm is not None and step.accel_norm < 0.0
            else 0.0
        )
        accel_s = (
            clamp01(step.accel_norm / pair_cfg.decel_full_scale_norm)
            if step.accel_norm is not None and step.accel_norm > 0.0
            else 0.0
        )
        head_s = 0.0
        if (
            i > 0
            and step.direction_deg is not None
            and steps[i - 1].direction_deg is not None
            and step.frame - steps[i - 1].frame <= window_cfg.max_gap_frames
            and step.speed_norm_smooth is not None
            and step.speed_norm_smooth >= pair_cfg.min_moving_speed_norm
        ):
            delta = abs(angular_diff_deg(steps[i - 1].direction_deg, step.direction_deg))  # type: ignore[arg-type]
            head_s = clamp01(delta / pair_cfg.heading_full_scale_deg)
        scores[step.frame] = max(decel_s, accel_s, head_s)
    return scores


def _select_pair_anchor(
    common: List[int],
    raw_dists: List[float],
    smooth_norm_dists: List[Optional[float]],
    ious: List[float],
    disrupt_a: Dict[int, float],
    disrupt_b: Dict[int, float],
    fps: float,
    window_cfg: WindowConfig,
    pair_cfg: PairDetectionConfig,
) -> Tuple[int, float]:
    """Select anchor index ``t0`` combining proximity and local kinematic disruption."""
    hit_half = max(1, round(window_cfg.impact_half_window_s * fps))
    spatial_scores: List[float] = []
    for d_norm, iou in zip(smooth_norm_dists, ious):
        prox_s = (
            clamp01(1.0 - d_norm / pair_cfg.max_pair_d_norm)
            if d_norm is not None
            else 0.0
        )
        iou_s = clamp01(iou / pair_cfg.iou_support_scale)
        spatial_scores.append(max(prox_s, iou_s))

    # Prefer frames where the pair is actually near each other or overlapping.
    candidate_indices = [
        i for i, sp in enumerate(spatial_scores) if sp > 0.0
    ]
    if not candidate_indices:
        valid_d = [i for i, val in enumerate(smooth_norm_dists) if val is not None]
        if valid_d:
            best_i = min(valid_d, key=lambda i: smooth_norm_dists[i])  # type: ignore[arg-type, return-value]
        else:
            best_i = min(range(len(common)), key=lambda i: raw_dists[i])
        return best_i, 0.0

    best_idx = candidate_indices[0]
    best_tuple: Optional[Tuple[float, float, float]] = None

    for i in candidate_indices:
        f_i = common[i]
        kin_a = 0.0
        kin_b = 0.0
        for j in range(len(common)):
            f_j = common[j]
            if abs(f_j - f_i) <= hit_half:
                da = disrupt_a.get(f_j, 0.0)
                db = disrupt_b.get(f_j, 0.0)
                if da > kin_a:
                    kin_a = da
                if db > kin_b:
                    kin_b = db

        combined_kin = 0.5 * (kin_a + kin_b)
        mutual_kin = min(kin_a, kin_b)
        score = (
            0.45 * spatial_scores[i]
            + 0.35 * combined_kin
            + 0.20 * mutual_kin
        )
        d_val = (
            smooth_norm_dists[i]
            if smooth_norm_dists[i] is not None
            else raw_dists[i]
        )
        key = (score, -d_val, -float(f_i))
        if best_tuple is None or key > best_tuple:
            best_tuple = key
            best_idx = i

    return best_idx, (best_tuple[0] if best_tuple is not None else 0.0)


def extract_pair_interaction(
    track_a: NormalizedTrack,
    track_b: NormalizedTrack,
    fps: float,
    window_cfg: WindowConfig,
    quality_cfg: TrackQualityConfig,
    pair_cfg: PairDetectionConfig,
) -> Optional[PairInteractionEvent]:
    """Detect anchor frame ``t0`` and extract normalized interaction features."""
    common = sorted(
        set(track_a.points_by_frame.keys()) & set(track_b.points_by_frame.keys())
    )
    if not common:
        return None

    # Compute raw distance, normalized distance, and IoU across common frames.
    raw_dists: List[float] = []
    norm_dists: List[Optional[float]] = []
    ious: List[float] = []

    for f in common:
        pt_a = track_a.points_by_frame[f]
        pt_b = track_b.points_by_frame[f]
        dist_px = centre_distance_px(pt_a, pt_b)
        raw_dists.append(dist_px)

        scale = 0.5 * (
            track_a.steps_by_frame[f].diag_px + track_b.steps_by_frame[f].diag_px
        )
        if scale <= 0.0:
            scale = 0.5 * (track_a.median_diag_px + track_b.median_diag_px)
        norm_dists.append(dist_px / scale if scale > 0.0 else None)
        ious.append(bbox_iou(pt_a, pt_b))

    smooth_norm_dists = gap_aware_rolling_median(
        common,
        norm_dists,
        window=window_cfg.smoothing_window,
        max_gap_frames=window_cfg.max_gap_frames,
    )

    # Anchor frame t0: combine local spatial proximity/overlap with local
    # kinematic disruption so bystanders cannot hijack another frame's crash.
    disrupt_a = _track_disruption_by_frame(track_a, window_cfg, pair_cfg)
    disrupt_b = _track_disruption_by_frame(track_b, window_cfg, pair_cfg)
    anchor_idx, anchor_score = _select_pair_anchor(
        common, raw_dists, smooth_norm_dists, ious,
        disrupt_a, disrupt_b, fps, window_cfg, pair_cfg,
    )
    anchor_frame = common[anchor_idx]

    pre_start, pre_end, hit_start, hit_end, post_start, post_end = window_frames(
        anchor_frame, fps, window_cfg
    )

    # Local analysis-window minimum distance (never pulled from an unrelated
    # part of the video outside [pre_start, post_end]).
    win_common_idx = [
        i for i, f in enumerate(common) if pre_start <= f <= post_end
    ]
    if not win_common_idx:
        win_common_idx = [anchor_idx]

    win_valid_d_indices = [
        i for i in win_common_idx if smooth_norm_dists[i] is not None
    ]
    if win_valid_d_indices:
        min_idx = min(win_valid_d_indices, key=lambda i: smooth_norm_dists[i])  # type: ignore[arg-type, return-value]
        min_d_norm: Optional[float] = smooth_norm_dists[min_idx]
    else:
        min_idx = min(win_common_idx, key=lambda i: raw_dists[i])
        min_d_norm = None
    min_dist_px = raw_dists[min_idx]
    frame_of_min_distance = common[min_idx]

    # Strict impact-window spatial stats ([hit_start, hit_end]) used for
    # pair-local verification and competing-pair ranking.
    impact_common_idx = [
        i for i, f in enumerate(common) if hit_start <= f <= hit_end
    ]
    impact_valid_d = [
        smooth_norm_dists[i]
        for i in impact_common_idx
        if smooth_norm_dists[i] is not None
    ]
    impact_min_d_norm: Optional[float] = (
        min(impact_valid_d) if impact_valid_d else None  # type: ignore[arg-type]
    )
    impact_ious = [ious[i] for i in impact_common_idx]
    impact_max_iou: Optional[float] = max(impact_ious) if impact_ious else None
    impact_frames_with_overlap = sum(1 for val in impact_ious if val > 0.0)
    impact_common_frames = len(impact_common_idx)

    # Closing rate over the pre-event common frames ending at anchor_frame.
    pre_common_idx = [
        i
        for i, f in enumerate(common)
        if pre_start <= f <= anchor_frame and smooth_norm_dists[i] is not None
    ]
    closing_rate_norm: Optional[float] = None
    if len(pre_common_idx) >= 2:
        i0, i1 = pre_common_idx[0], pre_common_idx[-1]
        elapsed = (common[i1] - common[i0]) / fps
        if elapsed > 0.0:
            closing_rate_norm = (
                smooth_norm_dists[i0] - smooth_norm_dists[i1]  # type: ignore[operator]
            ) / elapsed

    # Raw approach speed across full common window (for reporting adapter).
    dist_start_px = raw_dists[0]
    dist_end_px = raw_dists[-1]
    approach_speed_px: Optional[float] = None
    if len(common) >= 2:
        total_elapsed = (common[-1] - common[0]) / fps
        if total_elapsed > 0.0:
            approach_speed_px = (dist_start_px - dist_end_px) / total_elapsed

    # Supporting IoU summary across analysis window.
    win_ious = [ious[i] for i in win_common_idx]
    win_frames_list = [common[i] for i in win_common_idx]
    max_iou = max(win_ious) if win_ious else None
    mean_iou = (sum(win_ious) / len(win_ious)) if win_ious else None
    overlap_frames = [
        f for f, iou in zip(win_frames_list, win_ious) if iou > 0.0
    ]
    frames_with_overlap = len(overlap_frames)
    interaction_span = (
        (overlap_frames[-1] - overlap_frames[0] + 1) if overlap_frames else None
    )
    interaction_density = (
        frames_with_overlap / len(win_frames_list) if win_frames_list else None
    )

    # Local reliability gating around t0.
    rel_a, ok_a, note_a = assess_local_reliability(
        track_a, pre_start, post_end, quality_cfg
    )
    rel_b, ok_b, note_b = assess_local_reliability(
        track_b, pre_start, post_end, quality_cfg
    )
    rel_notes = [n for ok, n in ((ok_a, note_a), (ok_b, note_b)) if not ok]
    class_warning = (rel_a.class_change_count > 0) or (rel_b.class_change_count > 0)

    # Per-track normalized & raw kinematic metrics.
    m_a = _track_window_metrics(
        track_a, pre_start, pre_end, hit_start, hit_end, post_start, post_end,
        fps, window_cfg, pair_cfg,
    )
    m_b = _track_window_metrics(
        track_b, pre_start, pre_end, hit_start, hit_end, post_start, post_end,
        fps, window_cfg, pair_cfg,
    )

    drop_a: Optional[float] = m_a["speed_drop"]  # type: ignore[assignment]
    drop_b: Optional[float] = m_b["speed_drop"]  # type: ignore[assignment]
    valid_drops = [d for d in (drop_a, drop_b) if d is not None]
    combined_drop = clamp01(sum(valid_drops) / len(valid_drops)) if valid_drops else None

    decel_a: Optional[float] = m_a["max_decel_norm"]  # type: ignore[assignment]
    decel_b: Optional[float] = m_b["max_decel_norm"]  # type: ignore[assignment]
    valid_decels = [d for d in (decel_a, decel_b) if d is not None]
    max_decel_norm = max(valid_decels) if valid_decels else None

    head_a: Optional[float] = m_a["max_head"]  # type: ignore[assignment]
    head_b: Optional[float] = m_b["max_head"]  # type: ignore[assignment]
    valid_heads = [h for h in (head_a, head_b) if h is not None]
    max_heading = max(valid_heads) if valid_heads else None

    abn_frames_a: int = m_a["abn_frames"]  # type: ignore[assignment]
    abn_frames_b: int = m_b["abn_frames"]  # type: ignore[assignment]
    abn_ratio_a: Optional[float] = m_a["abn_ratio"]  # type: ignore[assignment]
    abn_ratio_b: Optional[float] = m_b["abn_ratio"]  # type: ignore[assignment]
    abn_dur_a: Optional[float] = m_a["abn_dur_s"]  # type: ignore[assignment]
    abn_dur_b: Optional[float] = m_b["abn_dur_s"]  # type: ignore[assignment]

    # Pick the more strongly affected track for pair persistence reporting.
    if (abn_ratio_a or -1.0) >= (abn_ratio_b or -1.0):
        best_frames, best_ratio, best_dur = abn_frames_a, abn_ratio_a, abn_dur_a
    else:
        best_frames, best_ratio, best_dur = abn_frames_b, abn_ratio_b, abn_dur_b

    return PairInteractionEvent(
        track_id_a=track_a.track_id,
        track_id_b=track_b.track_id,
        anchor_frame=anchor_frame,
        analysis_start_frame=pre_start,
        analysis_end_frame=post_end,
        common_frames=len(win_frames_list),
        pre_samples_a=m_a["pre_samples"],  # type: ignore[arg-type]
        post_samples_a=m_a["post_samples"],  # type: ignore[arg-type]
        pre_samples_b=m_b["pre_samples"],  # type: ignore[arg-type]
        post_samples_b=m_b["post_samples"],  # type: ignore[arg-type]
        local_reliability_a=rel_a,
        local_reliability_b=rel_b,
        local_reliable_a=ok_a,
        local_reliable_b=ok_b,
        local_reliability_note="; ".join(rel_notes) if rel_notes else "ok",
        class_change_warning=class_warning,
        closing_rate_norm=closing_rate_norm,
        approach_speed_px_per_s=approach_speed_px,
        distance_at_start_px=dist_start_px,
        distance_at_end_px=dist_end_px,
        min_d_norm=min_d_norm,
        min_centre_distance_px=min_dist_px,
        frame_of_min_distance=frame_of_min_distance,
        max_iou=max_iou,
        mean_iou=mean_iou,
        frames_with_overlap=frames_with_overlap,
        interaction_span_frames=interaction_span,
        interaction_density=interaction_density,
        pre_med_speed_norm_a=m_a["pre_med"],  # type: ignore[arg-type]
        post_med_speed_norm_a=m_a["post_med"],  # type: ignore[arg-type]
        pre_med_speed_norm_b=m_b["pre_med"],  # type: ignore[arg-type]
        post_med_speed_norm_b=m_b["post_med"],  # type: ignore[arg-type]
        speed_drop_a=drop_a,
        speed_drop_b=drop_b,
        combined_speed_drop=combined_drop,
        post_speed_ratio_a=m_a["post_ratio"],  # type: ignore[arg-type]
        post_speed_ratio_b=m_b["post_ratio"],  # type: ignore[arg-type]
        post_mean_speed_px_a=m_a["post_px_mean"],  # type: ignore[arg-type]
        post_mean_speed_px_b=m_b["post_px_mean"],  # type: ignore[arg-type]
        max_decel_norm_a=decel_a,
        max_decel_norm_b=decel_b,
        max_decel_norm=max_decel_norm,
        max_decel_px_per_s2_a=m_a["max_decel_px"],  # type: ignore[arg-type]
        max_decel_px_per_s2_b=m_b["max_decel_px"],  # type: ignore[arg-type]
        max_heading_change_deg_a=head_a,
        max_heading_change_deg_b=head_b,
        max_heading_change_deg=max_heading,
        abnormal_post_frames_a=abn_frames_a,
        abnormal_post_frames_b=abn_frames_b,
        post_abnormal_ratio_a=abn_ratio_a,
        post_abnormal_ratio_b=abn_ratio_b,
        post_abnormal_duration_s_a=abn_dur_a,
        post_abnormal_duration_s_b=abn_dur_b,
        best_post_abnormal_frames=best_frames,
        best_post_abnormal_ratio=best_ratio,
        best_post_abnormal_duration_s=best_dur,
        max_accel_norm_a=m_a["max_accel_norm"],  # type: ignore[arg-type]
        max_accel_norm_b=m_b["max_accel_norm"],  # type: ignore[arg-type]
        impact_min_d_norm=impact_min_d_norm,
        impact_max_iou=impact_max_iou,
        impact_frames_with_overlap=impact_frames_with_overlap,
        impact_common_frames=impact_common_frames,
        anchor_selection_score=anchor_score,
    )
