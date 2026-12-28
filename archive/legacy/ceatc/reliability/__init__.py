"""CEATC reliability layer (Step 1: descriptive per-track statistics only).

No reliability boundaries, score weights, or pass/fail quality labels are
defined here; those are deliberately deferred until CEATC is evaluated on a
broader positive/negative sample.
"""

from .track_quality import TrackQuality, compute_track_quality, compute_all

__all__ = ['TrackQuality', 'compute_track_quality', 'compute_all']
