"""Track Reliability Module (TRM) — Step 1 of CEATC.

Provides five reliability indicators for a single track, computed from its
``TrajectoryPoint`` sequence.  The indicators are designed to flag tracks whose
observations are noisy, fragmented, or geometrically inconsistent before any
motion or interaction analysis begins.

Indicators (each normalised to [0, 1])
---------------------------------------
1. detection_confidence  — mean detection confidence across observed frames.
2. track_continuity      — ratio of observed frames to the full span
                           (first_frame … last_frame inclusive).
3. missing_observations  — complement of the gap severity: 1 when every frame
                           in the span is observed, decreasing as the worst
                           single gap grows.  See note on gap metric below.
4. bbox_consistency      — stability of bounding-box size across the trajectory,
                           expressed as 1 - CoV(diagonal), clamped to [0, 1].
5. identity_consistency  — always ``None`` in this implementation because no
                           ground-truth identity evidence is available from
                           the ByteTrack CSV alone.  Class-name consistency
                           is recorded separately as ``class_change_count``
                           in ``ReliabilityResult`` and is not substituted
                           for identity consistency.

Combined score
--------------
A weighted mean of the five indicators using configurable, non-negative weights
that are normalised to sum to 1.  Default weights are equal (0.2 each).

Unavailability
--------------
Any indicator that cannot be computed (e.g. a single-point track has no span
for continuity, or a track with identical bbox sizes has zero standard deviation)
is returned as ``None`` rather than a fabricated value.  The combined score
excludes unavailable indicators and re-normalises the remaining weights.  If
all indicators are unavailable the combined score is also ``None``.

Design decisions documented
----------------------------
- Gap metric: the ``missing_observations`` indicator uses the *largest single
  consecutive gap* (max step between successive observed frames minus one) as
  the gap severity, divided by the span length.  A single large gap is treated
  as more harmful than many small ones, which matches the CEATC concern about
  tracker fragmentation breaking trajectory continuity.  This choice is
  explicit and can be revisited without changing the public interface.
- Class changes are recorded as ``class_change_count`` in ``ReliabilityResult``
  as a raw diagnostic.  They are NOT used to compute ``identity_consistency``
  and are NOT labelled "ID switches".  A class-name flip in a ByteTrack CSV
  may reflect a detector label change, a tracker re-identification artefact,
  or a genuine re-entry; the distinction requires ground-truth annotation
  that is not available here.  Because no independent identity evidence is
  available from the CSV, ``identity_consistency`` is always ``None``.  The
  combined score excludes it and re-normalises over the remaining four
  indicators, so its absence does not artificially reduce the score.
- No threshold distinguishes "reliable" from "unreliable".  The numeric outputs
  are inputs to downstream CEATC analysis; thresholds are intentionally deferred.
- Weights sum to 1 after normalisation.  Passing all-zero weights raises
  ``ValueError`` because no combined score could be meaningful.

What this module does NOT do
-----------------------------
- Does not interpolate missing frames.
- Does not classify accidents or assign severity.
- Does not load models, CSVs, or datasets directly.
- Does not write any output files.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ceatc.io.trajectories import TrajectoryPoint

# ---------------------------------------------------------------------------
# Default weights
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: Dict[str, float] = {
    'detection_confidence': 0.2,
    'track_continuity':     0.2,
    'missing_observations': 0.2,
    'bbox_consistency':     0.2,
    'identity_consistency': 0.2,
}

INDICATOR_NAMES = tuple(DEFAULT_WEIGHTS)

# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndicatorValues:
    """Raw [0, 1] value for each reliability indicator, or None if unavailable.

    ``None`` means the indicator could not be computed for this track (e.g.
    a one-point track has no span).  It does not mean the track is unreliable.
    """

    detection_confidence:  Optional[float]
    track_continuity:      Optional[float]
    missing_observations:  Optional[float]
    bbox_consistency:      Optional[float]
    identity_consistency:  Optional[float]
    # NOTE: identity_consistency is always None in this implementation.
    # Class-name consistency is not a substitute for tracking-identity
    # evidence, which the ByteTrack CSV does not provide.  It is recorded
    # separately as class_change_count in ReliabilityResult.  The combined
    # score re-normalises over whichever indicators are available, so a
    # permanently None identity_consistency does not reduce the score
    # relative to the other four indicators.


@dataclass(frozen=True)
class ReliabilityResult:
    """Full reliability assessment for one track over a specified window.

    Attributes
    ----------
    track_id:
        The ByteTrack-assigned integer identity of the assessed track.
    window_start:
        First frame included in the window (inclusive).
    window_end:
        Last frame included in the window (inclusive).
    observed_in_window:
        Number of TrajectoryPoints whose frame falls within the window.
    span_in_window:
        ``window_end - window_start + 1``; the number of frames the window spans.
    missing_in_window:
        ``span_in_window - observed_in_window``.
    max_gap_in_window:
        Largest consecutive run of missing frames within the window.  Zero
        when the track is fully observed; None when fewer than two points fall
        in the window.
    dominant_class:
        The modal class name among points in the window.
    class_change_count:
        Number of class-name changes between successive observed frames.
        A change is recorded; it is not labelled an ID switch.
    indicators:
        Per-indicator [0, 1] values (or None when unavailable).
    combined_score:
        Weighted mean of available indicators, normalised over available
        weights.  None if all indicators are unavailable.
    weights_used:
        The effective per-indicator weight fractions actually applied (after
        dropping unavailable indicators and re-normalising).
    """

    track_id:            int
    window_start:        int
    window_end:          int
    observed_in_window:  int
    span_in_window:      int
    missing_in_window:   int
    max_gap_in_window:   Optional[int]
    dominant_class:      Optional[str]
    class_change_count:  int
    indicators:          IndicatorValues
    combined_score:      Optional[float]
    weights_used:        Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual indicator functions
# ---------------------------------------------------------------------------


def detection_confidence_indicator(
    points: Sequence[TrajectoryPoint],
) -> Optional[float]:
    """Mean detection confidence over ``points``.

    Returns None for an empty sequence.
    """
    if not points:
        return None
    return statistics.fmean(p.confidence for p in points)


def track_continuity_indicator(
    points: Sequence[TrajectoryPoint],
    span: int,
) -> Optional[float]:
    """Ratio of observed frames to span length.

    Requires at least two observations to be meaningful: a single observed
    frame within any window tells us nothing about whether the tracker
    maintained continuity across that window.

    Returns None when ``span`` is zero or negative, or when fewer than two
    observations are available within the window.
    """
    if span <= 0 or len(points) < 2:
        return None
    observed = len(points)
    return min(1.0, observed / span)


def missing_observations_indicator(
    points: Sequence[TrajectoryPoint],
    span: int,
) -> Optional[float]:
    """Gap-severity complement: 1.0 when fully observed, lower for larger gaps.

    Uses the largest single consecutive gap (max step between successive
    observed frame numbers minus one) divided by the span length as the gap
    severity.  Subtracting from 1.0 and clamping to [0, 1] gives the indicator.

    Returns None when fewer than two points are available (no gap can exist),
    or when span is zero or negative.
    """
    if span <= 0 or len(points) < 2:
        return None
    frames = sorted(p.frame for p in points)
    steps = [b - a for a, b in zip(frames, frames[1:])]
    max_gap = max(steps) - 1          # consecutive missing frames in that step
    severity = max_gap / span          # fraction of span consumed by worst gap
    return max(0.0, 1.0 - severity)


def bbox_consistency_indicator(
    points: Sequence[TrajectoryPoint],
) -> Optional[float]:
    """Bounding-box size stability: 1 - coefficient of variation of diagonal.

    Uses ``pstdev / mean`` as the CoV.  Returns None when fewer than two
    points exist (no variation can be measured) or when the mean diagonal is
    zero (degenerate boxes).
    """
    if len(points) < 2:
        return None
    diagonals = [math.hypot(p.width, p.height) for p in points]
    mean_diag = statistics.fmean(diagonals)
    if mean_diag <= 0.0:
        return None
    cov = statistics.pstdev(diagonals) / mean_diag
    return max(0.0, 1.0 - cov)


def identity_consistency_indicator(
    points: Sequence[TrajectoryPoint],
) -> Optional[float]:
    """Return None: identity consistency cannot be determined from this data.

    The ByteTrack CSV contains no ground-truth identity evidence; the only
    per-frame information available is the detector's class label, which
    reflects appearance classification, not tracker-identity continuity.
    Using class-label consistency as a proxy for identity consistency would
    conflate two distinct concepts and could mislead downstream CEATC steps.

    Class-name changes are recorded separately as ``class_change_count`` in
    ``ReliabilityResult`` and remain available as a diagnostic, but they are
    not used to populate this indicator.

    This function accepts ``points`` for interface uniformity and to allow a
    future implementation to supply real identity evidence (e.g. re-id
    embeddings or ground-truth annotations) without changing the call site.
    """
    return None  # no independent identity evidence available


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------


def _window_points(
    trajectory: List[TrajectoryPoint],
    start: int,
    end: int,
) -> List[TrajectoryPoint]:
    """Return points whose frame falls within [start, end] inclusive."""
    return [p for p in trajectory if start <= p.frame <= end]


def _max_gap(points: Sequence[TrajectoryPoint]) -> Optional[int]:
    """Largest consecutive run of missing frames between successive observations.

    Returns None when fewer than two points are present.
    Zero when all successive steps are exactly 1.
    """
    if len(points) < 2:
        return None
    frames = sorted(p.frame for p in points)
    steps = [b - a for a, b in zip(frames, frames[1:])]
    return max(steps) - 1


def _class_change_count(points: Sequence[TrajectoryPoint]) -> int:
    """Count transitions where the class name changes between successive frames.

    Recorded as a raw count; not labelled an ID switch.
    """
    changes = 0
    for a, b in zip(points, points[1:]):
        if a.class_name != b.class_name:
            changes += 1
    return changes


def _dominant_class(points: Sequence[TrajectoryPoint]) -> Optional[str]:
    """Modal class name among ``points``, or None for an empty sequence."""
    if not points:
        return None
    class_counts: Dict[str, int] = {}
    for p in points:
        class_counts[p.class_name] = class_counts.get(p.class_name, 0) + 1
    return max(class_counts, key=lambda k: class_counts[k])


# ---------------------------------------------------------------------------
# Weight validation and normalisation
# ---------------------------------------------------------------------------


def _validate_and_normalise_weights(
    weights: Dict[str, float],
) -> Dict[str, float]:
    """Validate and normalise a weights dict.

    Accepts any subset of INDICATOR_NAMES as keys.  Missing keys are set to
    zero.  Raises ``ValueError`` for negative weights or an all-zero total.
    Returns a new dict with values summing to 1.0.
    """
    full: Dict[str, float] = {name: 0.0 for name in INDICATOR_NAMES}
    for key, value in weights.items():
        if key not in INDICATOR_NAMES:
            raise ValueError(
                f'unknown indicator name {key!r}; '
                f'valid names: {list(INDICATOR_NAMES)}')
        if value < 0.0:
            raise ValueError(
                f'weight for {key!r} must be non-negative (got {value})')
        full[key] = value
    total = sum(full.values())
    if total <= 0.0:
        raise ValueError(
            'sum of weights must be positive; received all-zero or empty weights')
    return {name: full[name] / total for name in INDICATOR_NAMES}


# ---------------------------------------------------------------------------
# Combined score
# ---------------------------------------------------------------------------


def _combined_score(
    indicators: IndicatorValues,
    weights: Dict[str, float],
) -> tuple[Optional[float], Dict[str, float]]:
    """Weighted mean over available indicators; re-normalises missing weights.

    Returns (combined_score, effective_weights_used).

    combined_score is None when fewer than two indicators are available.
    A single available indicator provides no cross-indicator evidence and
    is not sufficient to form a meaningful combined reliability score.
    When two or more indicators are available, their weights are
    re-normalised to sum to 1 over only those indicators and the weighted
    mean is computed.  Unavailable indicators are excluded entirely; they
    are never replaced with zero.
    """
    available = {
        name: getattr(indicators, name)
        for name in INDICATOR_NAMES
        if getattr(indicators, name) is not None
    }
    if len(available) < 2:
        return None, {}

    available_weight_sum = sum(weights[name] for name in available)
    if available_weight_sum <= 0.0:
        return None, {}

    effective: Dict[str, float] = {
        name: weights[name] / available_weight_sum
        for name in available
    }
    score = sum(effective[name] * available[name] for name in available)
    return score, effective


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def assess_track(
    trajectory: List[TrajectoryPoint],
    *,
    window_start: Optional[int] = None,
    window_end:   Optional[int] = None,
    weights:      Optional[Dict[str, float]] = None,
) -> ReliabilityResult:
    """Assess the reliability of one track over an observation window.

    Parameters
    ----------
    trajectory:
        Frame-sorted list of ``TrajectoryPoint`` for a single track, as
        returned by ``build_trajectories()`` or ``trajectory_for()``.  Must
        be non-empty and must contain points from exactly one ``track_id``.
    window_start:
        First frame of the assessment window (inclusive).  Defaults to the
        first frame present in the trajectory.
    window_end:
        Last frame of the assessment window (inclusive).  Defaults to the
        last frame present in the trajectory.
    weights:
        Dict mapping indicator names to non-negative floats.  Defaults to
        equal weights (0.2 each).  Keys must be a subset of
        ``INDICATOR_NAMES``.  Values are normalised to sum to 1 internally.

    Returns
    -------
    A ``ReliabilityResult`` containing raw indicator values, the combined
    score, the effective weights applied, and window-level statistics.

    Raises
    ------
    ValueError
        If ``trajectory`` is empty, contains points from more than one
        ``track_id``, or ``weights`` contains invalid entries.
    """
    if not trajectory:
        raise ValueError('trajectory is empty; nothing to assess')

    track_ids = {p.track_id for p in trajectory}
    if len(track_ids) != 1:
        raise ValueError(
            f'trajectory contains {len(track_ids)} distinct track IDs '
            f'({sorted(track_ids)}); assess_track() expects exactly one')

    track_id = trajectory[0].track_id

    # Resolve window bounds
    all_frames  = [p.frame for p in trajectory]
    win_start   = window_start if window_start is not None else min(all_frames)
    win_end     = window_end   if window_end   is not None else max(all_frames)
    if win_end < win_start:
        raise ValueError(
            f'window_end ({win_end}) must be >= window_start ({win_start})')

    win_points = _window_points(trajectory, win_start, win_end)
    span       = win_end - win_start + 1
    observed   = len(win_points)
    missing    = span - observed

    # Normalise weights
    effective_weights = _validate_and_normalise_weights(
        weights if weights is not None else DEFAULT_WEIGHTS)

    # Compute indicators
    indic = IndicatorValues(
        detection_confidence = detection_confidence_indicator(win_points),
        track_continuity     = track_continuity_indicator(win_points, span),
        missing_observations = missing_observations_indicator(win_points, span),
        bbox_consistency     = bbox_consistency_indicator(win_points),
        identity_consistency = identity_consistency_indicator(win_points),
    )

    score, weights_used = _combined_score(indic, effective_weights)

    return ReliabilityResult(
        track_id           = track_id,
        window_start       = win_start,
        window_end         = win_end,
        observed_in_window = observed,
        span_in_window     = span,
        missing_in_window  = missing,
        max_gap_in_window  = _max_gap(win_points),
        dominant_class     = _dominant_class(win_points),
        class_change_count = _class_change_count(win_points),
        indicators         = indic,
        combined_score     = score,
        weights_used       = weights_used,
    )
