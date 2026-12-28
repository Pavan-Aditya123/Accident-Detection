"""CEATC Step 1 package: offline trajectory, motion, and reliability layers.

This package currently provides read-only data access over existing ByteTrack
CSV outputs, geometry/motion computation with explicit frame-gap handling, and
per-track reliability statistics. It intentionally contains no accident
classification, no severity classification, no thresholds, and no model
loading; those belong to later CEATC steps once validated on broader data.
"""

__version__ = '0.1.0'
