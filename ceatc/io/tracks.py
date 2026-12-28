"""Reader and validator for the verified ByteTrack tracking CSV schema.

Input schema (exact, order-insensitive but name-exact):

    frame,track_id,class,confidence,x1,y1,x2,y2

The reader validates the header, coerces numerics strictly, validates bounding
boxes, preserves every original observation (including its source row number),
and provides convenient grouping by track ID. Malformed or empty inputs raise
:class:`TrackParseError` with a clear message; nothing is silently dropped or
repaired. No dataset, model, or output file is touched by this module.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REQUIRED_COLUMNS = (
    'frame', 'track_id', 'class', 'confidence', 'x1', 'y1', 'x2', 'y2',
)


class TrackParseError(ValueError):
    """Raised when a tracking CSV is empty, malformed, or schema-invalid."""


@dataclass(frozen=True)
class TrackObservation:
    """One preserved CSV row for a single tracked detection."""

    frame: int
    track_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    source_row: int
    source_path: str = ''


class TrackDataset:
    """Validated, read-only collection of tracking observations."""

    def __init__(
        self,
        observations: List[TrackObservation],
        source_path: str,
        *,
        allow_empty: bool = False,
        skipped_invalid_boxes: int = 0,
    ):
        if not observations and not allow_empty:
            raise TrackParseError(
                'tracking CSV contains no data rows '
                f'(source: {source_path or "<stream>"})')
        self.observations: List[TrackObservation] = list(observations)
        self.source_path: str = source_path
        self.skipped_invalid_boxes: int = skipped_invalid_boxes

    # -- construction ------------------------------------------------------

    @staticmethod
    def _parse_int(value: str, field: str, row_number: int) -> int:
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise TrackParseError(
                f'row {row_number}: field {field!r} is not numeric '
                f'(value {value!r})') from None
        if not math.isfinite(as_float) or as_float != int(as_float):
            raise TrackParseError(
                f'row {row_number}: field {field!r} must be an integer '
                f'value (value {value!r})')
        return int(as_float)

    @staticmethod
    def _parse_float(value: str, field: str, row_number: int) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise TrackParseError(
                f'row {row_number}: field {field!r} is not numeric '
                f'(value {value!r})') from None
        if not math.isfinite(number):
            raise TrackParseError(
                f'row {row_number}: field {field!r} is not finite '
                f'(value {value!r})')
        return number

    @classmethod
    def _validate_header(cls, header: Optional[List[str]]) -> None:
        if header is None:
            raise TrackParseError('tracking CSV has no header row')
        header_names = [name.strip() for name in header]
        missing = [c for c in REQUIRED_COLUMNS if c not in header_names]
        extra = [c for c in header_names if c not in REQUIRED_COLUMNS]
        if missing or extra:
            raise TrackParseError(
                'tracking CSV header does not match the required schema '
                f'{list(REQUIRED_COLUMNS)} (missing={missing}, extra={extra}, '
                f'found={header_names})')

    @classmethod
    def _parse_rows(
        cls,
        header: Optional[List[str]],
        rows: Iterable[List[str]],
        source_path: str,
        *,
        skip_invalid_boxes: bool = False,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[TrackObservation], int]:
        cls._validate_header(header)
        header_names = [name.strip() for name in header]
        indices = {name: position for position, name in enumerate(header_names)}

        def field(raw: List[str], name: str, row_number: int) -> str:
            try:
                return raw[indices[name]]
            except IndexError:
                raise TrackParseError(
                    f'row {row_number}: missing value for column {name!r} '
                    f'(raw={raw!r})') from None

        observations: List[TrackObservation] = []
        skipped_invalid_boxes = 0
        for row_number, raw in enumerate(rows, start=2):
            if len(raw) != len(header_names):
                raise TrackParseError(
                    f'row {row_number}: expected {len(header_names)} fields, '
                    f'found {len(raw)} (raw={raw!r})')
            frame = cls._parse_int(field(raw, 'frame', row_number), 'frame',
                                    row_number)
            track_id = cls._parse_int(field(raw, 'track_id', row_number),
                                      'track_id', row_number)
            class_name = field(raw, 'class', row_number).strip()
            if not class_name:
                raise TrackParseError(
                    f'row {row_number}: field "class" is empty')
            confidence = cls._parse_float(
                field(raw, 'confidence', row_number), 'confidence', row_number)
            if not (0.0 <= confidence <= 1.0):
                raise TrackParseError(
                    f'row {row_number}: confidence {confidence!r} outside '
                    f'[0, 1]')
            x1 = cls._parse_float(field(raw, 'x1', row_number), 'x1',
                                  row_number)
            y1 = cls._parse_float(field(raw, 'y1', row_number), 'y1',
                                  row_number)
            x2 = cls._parse_float(field(raw, 'x2', row_number), 'x2',
                                  row_number)
            y2 = cls._parse_float(field(raw, 'y2', row_number), 'y2',
                                  row_number)
            if skip_invalid_boxes:
                if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
                    fw, fh = float(frame_size[0]), float(frame_size[1])
                    x1 = max(0.0, min(fw, x1))
                    y1 = max(0.0, min(fh, y1))
                    x2 = max(0.0, min(fw, x2))
                    y2 = max(0.0, min(fh, y2))
                else:
                    x1 = max(0.0, x1)
                    y1 = max(0.0, y1)
                    x2 = max(0.0, x2)
                    y2 = max(0.0, y2)
                if x2 <= x1 or y2 <= y1:
                    skipped_invalid_boxes += 1
                    continue
            else:
                if x2 <= x1 or y2 <= y1:
                    raise TrackParseError(
                        f'row {row_number}: degenerate bounding box '
                        f'(x1={x1}, y1={y1}, x2={x2}, y2={y2}); require '
                        f'x2 > x1 and y2 > y1')
                if min(x1, y1, x2, y2) < 0.0:
                    raise TrackParseError(
                        f'row {row_number}: negative bounding-box coordinate '
                        f'(x1={x1}, y1={y1}, x2={x2}, y2={y2})')
            observations.append(TrackObservation(
                frame=frame, track_id=track_id, class_name=class_name,
                confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2,
                source_row=row_number, source_path=source_path))
        return observations, skipped_invalid_boxes

    @classmethod
    def load_csv(
        cls,
        path: str | Path,
        *,
        allow_empty: bool = False,
        skip_invalid_boxes: bool = False,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> 'TrackDataset':
        """Load and validate a tracking CSV file from disk."""
        csv_path = Path(path)
        if not csv_path.is_file():
            raise TrackParseError(f'tracking CSV not found: {csv_path}')
        with open(csv_path, 'r', encoding='utf-8', newline='') as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            observations, skipped = cls._parse_rows(
                header,
                reader,
                str(csv_path),
                skip_invalid_boxes=skip_invalid_boxes,
                frame_size=frame_size,
            )
        return cls(
            observations,
            str(csv_path),
            allow_empty=allow_empty,
            skipped_invalid_boxes=skipped,
        )

    @classmethod
    def load_rows(
        cls,
        header: Optional[List[str]],
        rows: Iterable[List[str]],
        source_path: str = '<stream>',
        *,
        allow_empty: bool = False,
        skip_invalid_boxes: bool = False,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> 'TrackDataset':
        """Load and validate rows from an in-memory stream (for tests)."""
        observations, skipped = cls._parse_rows(
            header,
            list(rows),
            source_path,
            skip_invalid_boxes=skip_invalid_boxes,
            frame_size=frame_size,
        )
        return cls(
            observations,
            source_path,
            allow_empty=allow_empty,
            skipped_invalid_boxes=skipped,
        )

    # -- accessors ---------------------------------------------------------

    @property
    def frame_min(self) -> int:
        return min(o.frame for o in self.observations)

    @property
    def frame_max(self) -> int:
        return max(o.frame for o in self.observations)

    @property
    def track_ids(self) -> List[int]:
        return sorted({o.track_id for o in self.observations})

    @property
    def class_names(self) -> List[str]:
        return sorted({o.class_name for o in self.observations})

    def by_track(self) -> Dict[int, List[TrackObservation]]:
        """Group observations by track ID, each group sorted by frame."""
        grouped: Dict[int, List[TrackObservation]] = {}
        for observation in self.observations:
            grouped.setdefault(observation.track_id, []).append(observation)
        for track_id in grouped:
            grouped[track_id].sort(key=lambda o: o.frame)
        return grouped

    def frames_for(self, track_id: int) -> List[int]:
        """Sorted observed frame numbers for one track."""
        return [o.frame for o in self.by_track().get(track_id, [])]

    def observation_for(self, track_id: int,
                        frame: int) -> Optional[TrackObservation]:
        """Return the observation for a track/frame pair, if present."""
        for observation in self.by_track().get(track_id, []):
            if observation.frame == frame:
                return observation
        return None
