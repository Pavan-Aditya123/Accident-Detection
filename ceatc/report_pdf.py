"""Single-page printable A4 Police Accident Investigation Report PDF generator.

Renders an ``IncidentReportData`` object into a compact, professional **one-page
A4** police report modelled after a classic incident-report layout (centered
underlined title, monochrome vector POLICE shield badge, bordered metadata box,
gray shaded section headers, square checkboxes, compact tables, lined remarks
box, signature lines, and bottom AI disclaimer).

Only genuinely available CCTV/analysis fields are populated automatically:
- Incident ID, CCTV Camera ID, Report Generation Date
- Accident location, road/highway name (when derivable), video-relative
  timestamp, single/multiple vehicle classification, vehicle count, severity,
  verification status
- Vehicle ByteTrack IDs and YOLO dominant vehicle classes (never registration
  numbers)
- Plain-language CCTV analysis summary (no raw IoU, pixel speeds, weights, or
  internal verification/reliability math)
- Original and annotated video references

Police-only fields (FIR number/date, registration numbers, injuries/fatalities,
contributing factors, applicable legal sections, officer details, remarks, and
signature) stay blank for manual completion.

Collision-type note: the active YOLO26s detector predicts four vehicle classes
(Car, Truck, Bus, Motorcycle) and does not classify specific collision types
(T-bone, rear-end, head-on, sideswipe, rollover, run-off-road). Accordingly,
only ``Single-vehicle accident`` is checked when supported by a confirmed
single-vehicle trajectory event; multi-vehicle or unsupported collision types
leave all collision-type checkboxes unchecked and state ``Undetermined``.

Uses only the Python standard library and PDF built-in Type1 fonts
(Helvetica / Helvetica-Bold, WinAnsi/Latin-1 encoding).
"""

from __future__ import annotations

import math
import re
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PAGE_W = 595.28
_PAGE_H = 841.89
_LEFT = 30.0
_RIGHT = _PAGE_W - 30.0
_WIDTH = _RIGHT - _LEFT  # 535.28 pt
_HIGHWAY_RE = re.compile(r"\b(NH|SH|MDR|EXPY|HWY)[- ]?\d+\b", re.IGNORECASE)


def sanitize_filename_component(value: object) -> str:
    """Return a filesystem-safe component derived from an incident ID."""
    text = str(value or "incident")
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return cleaned or "incident"


_TEXT_REPLACEMENTS = {
    "â€”": "--",
    "â€“": "-",
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "Â": "",
    "Ã©": "e",
    "Ã¨": "e",
    "—": "--",
    "–": "-",
    "―": "--",
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "•": "-",
    "↔": "<->",
    "→": "->",
    "✓": "X",
    "⚠": "!",
    "²": "2",
    "°": " deg",
}


def _pdf_text(value: object) -> str:
    text = str(value) if value is not None else ""
    for source, replacement in _TEXT_REPLACEMENTS.items():
        text = text.replace(source, replacement)
    text = text.replace("\r", " ").replace("\n", " ")
    return text.encode("latin-1", "replace").decode("latin-1")


def _pdf_escape(value: object) -> str:
    text = _pdf_text(value)
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _get(data: Any, name: str, default: Any = None) -> Any:
    return getattr(data, name, default) if data is not None else default


def _truncate_lines(
    value: object, max_chars: int, max_lines: int
) -> List[str]:
    """Wrap text strictly to ``max_chars`` and at most ``max_lines`` lines."""
    text = _pdf_text(value).strip()
    if not text:
        return []
    width = max(6, max_chars)
    wrapped = textwrap.wrap(
        text, width=width, break_long_words=True, break_on_hyphens=False
    )
    if not wrapped:
        return []
    if len(wrapped) <= max_lines:
        return wrapped
    kept = wrapped[:max_lines]
    last = kept[-1]
    if len(last) > max(3, width - 3):
        last = last[: max(3, width - 3)].rstrip()
    kept[-1] = last + "..."
    return kept


def _approx_text_width(text: str, size: float, bold: bool = False) -> float:
    factor = 0.55 if bold else 0.50
    return len(_pdf_text(text)) * size * factor


def _derive_road_name(location: str) -> str:
    """Extract highway/road label conservatively without inventing data."""
    loc = _pdf_text(location).strip()
    if not loc:
        return ""
    match = _HIGHWAY_RE.search(loc)
    if match:
        return match.group(0).upper()
    if "--" in loc:
        return loc.split("--", 1)[0].strip()
    return loc


def _verification_label(report_data: Any) -> str:
    outcome = _get(report_data, "verification_outcome")
    raw = getattr(outcome, "value", outcome) if outcome is not None else ""
    if str(raw).upper() == "CONFIRMED":
        return "CONFIRMED"
    return "UNDETERMINED"


def _severity_label(report_data: Any) -> str:
    sev = _get(report_data, "severity_level")
    raw = getattr(sev, "value", sev) if sev is not None else ""
    upper = str(raw).upper()
    if upper in ("LOW", "MODERATE", "HIGH"):
        return upper
    return "UNDETERMINED"


def _classification_label(accident_type: str, track_ids: Sequence[Any]) -> str:
    upper = accident_type.upper()
    if upper == "SINGLE_VEHICLE":
        return "Single Vehicle"
    if upper == "MULTI_VEHICLE":
        return "Multiple Vehicles"
    if len(track_ids) == 1:
        return "Single Vehicle"
    if len(track_ids) > 1:
        return "Multiple Vehicles"
    return "Undetermined"


def _collision_checkbox_state(
    accident_type: str, verification: str
) -> Tuple[set[str], str]:
    """Return ``(checked_labels, status_text)`` without unsupported guessing.

    Only ``Single-vehicle accident`` is supported directly by the active
    single-vehicle trajectory branch. Specific multi-vehicle collision types
    (T-bone, rear-end, head-on, sideswipe, rollover, run-off-road) are not
    classified by YOLO26s (vehicle classes only) or the trajectory detector.
    """
    if verification == "CONFIRMED" and accident_type.upper() == "SINGLE_VEHICLE":
        return (
            {"Single-vehicle accident"},
            "Single-vehicle accident (specific sub-type not classified)",
        )
    if accident_type.upper() == "MULTI_VEHICLE":
        return (
            set(),
            "Undetermined (collision type not classified by system)",
        )
    return set(), "Undetermined"


def _vehicle_display(
    tid: object, vehicle_classes: Dict[Any, Any]
) -> str:
    cls_name = vehicle_classes.get(tid) or vehicle_classes.get(str(tid))
    if cls_name:
        return f"Vehicle ID {tid} ({_pdf_text(cls_name)})"
    return f"Vehicle ID {tid}"


def _build_plain_findings(
    report_data: Any,
    accident_type: str,
    track_ids: Sequence[Any],
    vehicle_classes: Dict[Any, Any],
    verification: str,
    severity: str,
    video_rel_ts: str,
) -> str:
    """Build a concise, non-technical CCTV findings summary from real fields."""
    if report_data is None:
        return (
            "Structured CCTV analysis findings are not available for this "
            "report. Review the original and annotated footage manually."
        )

    # Vehicle reference phrasing using real ByteTrack IDs and classes.
    if len(track_ids) == 1:
        subj = _vehicle_display(track_ids[0], vehicle_classes)
        event_phrase = f"{subj} was involved in a detected single-vehicle event"
    elif len(track_ids) == 2:
        v1 = _vehicle_display(track_ids[0], vehicle_classes)
        v2 = _vehicle_display(track_ids[1], vehicle_classes)
        event_phrase = (
            f"{v1} and {v2} were involved in a detected multi-vehicle interaction"
        )
    elif len(track_ids) > 2:
        labels = ", ".join(
            _vehicle_display(tid, vehicle_classes) for tid in track_ids[:4]
        )
        event_phrase = (
            f"{labels} were involved in a detected multi-vehicle interaction"
        )
    else:
        event_phrase = (
            "Tracked vehicles were involved in a detected traffic incident"
        )

    if video_rel_ts:
        short_ts = video_rel_ts.split(" (", 1)[0]
        event_phrase += f" around video time {short_ts}"
    event_phrase += "."

    # Plain-English observations only (no IoU, px/s, weights, or raw scores).
    cues: List[str] = []
    if accident_type.upper() == "SINGLE_VEHICLE":
        dir_chg = _get(report_data, "sv_max_direction_change_deg")
        decel = _get(report_data, "sv_max_deceleration_px_per_s2")
        sdrop = _get(report_data, "sv_speed_drop_ratio")
        if decel is not None and decel > 0:
            cues.append("a sharp reduction in forward motion")
        if dir_chg is not None and dir_chg > 0:
            cues.append("an abrupt change in travel direction")
        if sdrop is not None and sdrop > 0:
            cues.append("sustained post-event slowing")
    else:
        approach = _get(report_data, "pair_approach_speed_px_per_s")
        sdrop = _get(report_data, "pair_combined_speed_drop_ratio")
        post_a = _get(report_data, "pair_track_a_post_event_mean_speed")
        post_b = _get(report_data, "pair_track_b_post_event_mean_speed")
        overlap_f = _get(report_data, "pair_frames_with_overlap", 0) or 0
        if approach is not None and approach > 0:
            cues.append("converging trajectories prior to the event")
        if sdrop is not None and sdrop > 0:
            cues.append("notable speed reduction across the interaction")
        if post_a is not None or post_b is not None:
            cues.append("post-interaction movement changes")
        if overlap_f > 0:
            cues.append("brief visual proximity between the tracked vehicles")

    if cues:
        if len(cues) == 1:
            obs_sentence = f"Observed evidence included {cues[0]}."
        elif len(cues) == 2:
            obs_sentence = f"Observed evidence included {cues[0]} and {cues[1]}."
        else:
            obs_sentence = (
                "Observed evidence included "
                + ", ".join(cues[:-1])
                + f", and {cues[-1]}."
            )
    else:
        obs_sentence = (
            "Trajectory and temporal checks were evaluated across the analyzed "
            "video window."
        )

    if verification == "CONFIRMED":
        if accident_type.upper() == "SINGLE_VEHICLE":
            type_sentence = (
                "The event was confirmed as a single-vehicle accident; a more "
                "specific sub-type (such as rollover or run-off-road) is not "
                "classified by the system."
            )
        else:
            type_sentence = (
                "The event was confirmed through temporal verification. The "
                "specific collision type is listed as Undetermined because the "
                "detector classifies vehicles rather than collision types."
            )
    else:
        type_sentence = (
            "Verification status is Undetermined; manual review of the CCTV "
            "footage is required."
        )

    if severity in ("LOW", "MODERATE", "HIGH"):
        sev_sentence = (
            f"The system assessed apparent visual severity as {severity} based "
            f"on observed movement changes."
        )
    else:
        sev_sentence = (
            "Apparent visual severity could not be determined from the available "
            "movement evidence."
        )

    id_note = (
        "Tracking IDs are system-generated identifiers and not vehicle "
        "registration numbers."
    )
    return " ".join([event_phrase, obs_sentence, type_sentence, sev_sentence, id_note])


class _SinglePagePdf:
    """Minimal pure-vector PDF canvas pinned to exactly one A4 page."""

    def __init__(self) -> None:
        self.cmds: List[str] = []

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill_gray: Optional[float] = None,
        fill_rgb: Optional[Tuple[float, float, float]] = None,
        stroke_gray: Optional[float] = 0.0,
        line_width: float = 0.6,
    ) -> None:
        if fill_rgb is not None:
            r, g, b = fill_rgb
            self.cmds.append(f"{r:.3f} {g:.3f} {b:.3f} rg")
            self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re f")
        elif fill_gray is not None:
            self.cmds.append(f"{fill_gray:.3f} g")
            self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re f")
        if stroke_gray is not None:
            self.cmds.append(f"{stroke_gray:.3f} G {line_width:.2f} w")
            self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re S")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        gray: float = 0.0,
        width: float = 0.6,
        dash: Optional[str] = None,
    ) -> None:
        if dash:
            self.cmds.append(f"[{dash}] 0 d")
        self.cmds.append(f"{gray:.3f} G {width:.2f} w")
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        if dash:
            self.cmds.append("[] 0 d")

    def text(
        self,
        x: float,
        y: float,
        value: object,
        *,
        size: float = 8.0,
        bold: bool = False,
        gray: float = 0.0,
    ) -> None:
        font = "/F2" if bold else "/F1"
        self.cmds.append(f"{gray:.3f} g")
        self.cmds.append(
            f"BT {font} {size:.2f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm "
            f"({_pdf_escape(value)}) Tj ET"
        )

    def centered_text(
        self,
        cx: float,
        y: float,
        value: object,
        *,
        size: float = 8.0,
        bold: bool = False,
        gray: float = 0.0,
    ) -> None:
        txt = _pdf_text(value)
        w = _approx_text_width(txt, size, bold=bold)
        self.text(cx - w / 2.0, y, txt, size=size, bold=bold, gray=gray)

    def draw_star(
        self,
        cx: float,
        cy: float,
        outer_r: float,
        inner_r: float,
        *,
        fill_gray: float = 1.0,
    ) -> None:
        pts: List[Tuple[float, float]] = []
        for i in range(10):
            angle = math.radians(90 + i * 36)
            r = outer_r if i % 2 == 0 else inner_r
            pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
        path = [f"{fill_gray:.3f} g"]
        path.append(f"{pts[0][0]:.2f} {pts[0][1]:.2f} m")
        for px, py in pts[1:]:
            path.append(f"{px:.2f} {py:.2f} l")
        path.append("h f")
        self.cmds.extend(path)

    def draw_police_badge(self, cx: float, top_y: float, bottom_y: float) -> None:
        """Draw a monochrome vector POLICE shield badge matching the reference."""
        h = top_y - bottom_y
        hw = h * 0.44
        # Classic shield silhouette: notched top, curved shoulders, tapered point.
        badge_path = [
            "0.07 g",
            f"{cx:.2f} {top_y:.2f} m",
            f"{cx + hw * 0.38:.2f} {top_y - h * 0.07:.2f} "
            f"{cx + hw * 0.68:.2f} {top_y - h * 0.02:.2f} "
            f"{cx + hw * 0.88:.2f} {top_y - h * 0.14:.2f} c",
            f"{cx + hw * 1.04:.2f} {top_y - h * 0.25:.2f} "
            f"{cx + hw * 0.90:.2f} {top_y - h * 0.40:.2f} "
            f"{cx + hw * 0.98:.2f} {top_y - h * 0.54:.2f} c",
            f"{cx + hw * 0.92:.2f} {top_y - h * 0.78:.2f} "
            f"{cx + hw * 0.42:.2f} {bottom_y + h * 0.10:.2f} "
            f"{cx:.2f} {bottom_y:.2f} c",
            f"{cx - hw * 0.42:.2f} {bottom_y + h * 0.10:.2f} "
            f"{cx - hw * 0.92:.2f} {top_y - h * 0.78:.2f} "
            f"{cx - hw * 0.98:.2f} {top_y - h * 0.54:.2f} c",
            f"{cx - hw * 0.90:.2f} {top_y - h * 0.40:.2f} "
            f"{cx - hw * 1.04:.2f} {top_y - h * 0.25:.2f} "
            f"{cx - hw * 0.88:.2f} {top_y - h * 0.14:.2f} c",
            f"{cx - hw * 0.68:.2f} {top_y - h * 0.02:.2f} "
            f"{cx - hw * 0.38:.2f} {top_y - h * 0.07:.2f} "
            f"{cx:.2f} {top_y:.2f} c",
            "h f",
        ]
        self.cmds.extend(badge_path)
        self.centered_text(cx, top_y - h * 0.35, "POLICE", size=9.2, bold=True, gray=1.0)
        # 5 white stars: 3 over 2, matching the reference emblem.
        top_star_y = top_y - h * 0.55
        bot_star_y = top_y - h * 0.74
        spread = hw * 0.42
        for sx in (cx - spread, cx, cx + spread):
            self.draw_star(sx, top_star_y, outer_r=5.2, inner_r=2.1, fill_gray=1.0)
        for sx in (cx - spread * 0.52, cx + spread * 0.52):
            self.draw_star(sx, bot_star_y, outer_r=5.2, inner_r=2.1, fill_gray=1.0)

    def checkbox(
        self,
        x: float,
        y: float,
        label: str,
        *,
        checked: bool = False,
        size: float = 9.0,
        label_size: float = 7.6,
    ) -> None:
        self.rect(
            x, y, size, size,
            fill_rgb=(0.93, 0.96, 0.99),
            stroke_gray=0.18,
            line_width=0.75,
        )
        if checked:
            self.cmds.extend([
                "0.05 G 1.45 w",
                f"{x + 1.8:.2f} {y + 4.4:.2f} m "
                f"{x + 3.8:.2f} {y + 2.1:.2f} l "
                f"{x + 7.4:.2f} {y + 7.2:.2f} l S",
            ])
        self.text(x + size + 5.0, y + 1.5, label, size=label_size, gray=0.05)

    def section_bar(self, top_y: float, title: str, right_note: str = "") -> float:
        h = 16.0
        bot = top_y - h
        self.rect(
            _LEFT, bot, _WIDTH, h,
            fill_gray=0.84, stroke_gray=0.10, line_width=0.7,
        )
        self.text(_LEFT + 6.0, bot + 4.8, title, size=8.0, bold=True, gray=0.06)
        if right_note:
            note_w = _approx_text_width(right_note, 6.8, bold=False)
            self.text(
                _RIGHT - 6.0 - note_w, bot + 5.0, right_note,
                size=6.8, bold=False, gray=0.22,
            )
        return bot

    def kv_cell(
        self,
        x: float,
        bot_y: float,
        w: float,
        h: float,
        label: str,
        value: object,
        *,
        value_size: float = 7.8,
        value_bold: bool = False,
        max_lines: int = 1,
        blank_line: bool = False,
    ) -> None:
        self.rect(x, bot_y, w, h, stroke_gray=0.35, line_width=0.5)
        self.text(x + 4.5, bot_y + h - 7.8, label, size=6.2, bold=True, gray=0.28)
        val_str = _pdf_text(value).strip()
        if val_str:
            max_chars = max(8, int((w - 10.0) / (value_size * (0.54 if value_bold else 0.50))))
            lines = _truncate_lines(val_str, max_chars, max_lines)
            if max_lines == 1:
                self.text(x + 4.5, bot_y + 4.5, lines[0], size=value_size, bold=value_bold)
            else:
                cursor = bot_y + h - 16.2
                for line in lines:
                    self.text(x + 4.5, cursor, line, size=value_size, bold=value_bold)
                    cursor -= value_size + 1.4
        elif blank_line:
            self.line(
                x + 4.5, bot_y + 4.2, x + w - 6.0, bot_y + 4.2,
                gray=0.55, width=0.45,
            )

    def stream_bytes(self) -> bytes:
        return "\n".join(self.cmds).encode("latin-1", "replace")


def _render_single_page(
    report_data: Any,
    incident_id: str,
    evidence_files: Optional[Dict[str, object]],
) -> bytes:
    c = _SinglePagePdf()

    incident_ref = sanitize_filename_component(incident_id).upper()
    camera_id = _pdf_text(_get(report_data, "camera_id", "") or "").strip() or "Not available"
    location = _pdf_text(_get(report_data, "cctv_location", "") or "").strip()
    road_name = _derive_road_name(location)
    accident_type = str(_get(report_data, "accident_type", "UNKNOWN") or "UNKNOWN")
    track_ids = list(_get(report_data, "track_ids", []) or [])
    vehicle_classes = dict(_get(report_data, "vehicle_classes", {}) or {})
    verification = _verification_label(report_data)
    severity = _severity_label(report_data)
    classification = _classification_label(accident_type, track_ids)
    report_date = datetime.now().strftime("%Y-%m-%d")

    raw_ts = _get(report_data, "timestamp")
    if raw_ts is None:
        video_rel_ts = ""
    elif hasattr(raw_ts, "isoformat"):
        video_rel_ts = ""
    else:
        video_rel_ts = _pdf_text(raw_ts).strip()

    evidence = evidence_files or {}
    orig_ref = _pdf_text(
        evidence.get("Original CCTV footage (dashboard URL)", "Not available")
    ).strip() or "Not available"
    ann_ref = _pdf_text(
        evidence.get("Annotated CEATC evidence video (dashboard URL)", "Not available")
    ).strip() or "Not available"

    # ── TITLE (y = 816..790) ──────────────────────────────────────────────
    title = "POLICE ACCIDENT INVESTIGATION REPORT"
    c.centered_text(_PAGE_W / 2.0, 801.0, title, size=14.0, bold=True, gray=0.05)
    tw = _approx_text_width(title, 14.0, bold=True)
    c.line(
        (_PAGE_W - tw) / 2.0, 798.5, (_PAGE_W + tw) / 2.0, 798.5,
        gray=0.05, width=1.1,
    )
    c.centered_text(
        _PAGE_W / 2.0, 789.0,
        "Template for police completion and review -- not an officially issued government form",
        size=6.4, gray=0.35,
    )

    # ── SECTION A: HEADER — POLICE BADGE + INCIDENT INFO BOX (y = 780..695) ──
    c.draw_police_badge(cx=88.0, top_y=777.0, bottom_y=697.0)

    box_x = 158.0
    box_w = _RIGHT - box_x  # 407.28 pt
    hdr_top = 780.0
    row_h = 17.0
    c.rect(box_x, hdr_top - 5 * row_h, box_w, 5 * row_h, stroke_gray=0.08, line_width=0.9)
    half_w = box_w / 2.0
    hdr_rows: List[Tuple[str, object, float, float]] = [
        ("Incident ID:", incident_ref, box_x, box_w),
        ("FIR Number:", "", box_x, half_w),
        ("FIR Date:", "", box_x + half_w, half_w),
        ("CCTV Camera ID:", camera_id, box_x, half_w),
        ("Report Generation Date:", report_date, box_x + half_w, half_w),
    ]
    # Row 0: Incident ID (full width)
    ry = hdr_top - row_h
    c.rect(box_x, ry, box_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + 6.0, ry + 5.3, "Incident ID:", size=7.2, bold=True, gray=0.20)
    c.text(box_x + 68.0, ry + 5.1, _truncate_lines(incident_ref, 56, 1)[0], size=8.3, bold=True)
    # Row 1: FIR Number | FIR Date (blank)
    ry -= row_h
    c.rect(box_x, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + 6.0, ry + 5.3, "FIR Number:", size=7.2, bold=True, gray=0.20)
    c.rect(box_x + half_w, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + half_w + 6.0, ry + 5.3, "FIR Date:", size=7.2, bold=True, gray=0.20)
    # Row 2: CCTV Camera ID | Report Generation Date
    ry -= row_h
    c.rect(box_x, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + 6.0, ry + 5.3, "CCTV Camera ID:", size=7.2, bold=True, gray=0.20)
    c.text(box_x + 76.0, ry + 5.3, camera_id, size=8.0, bold=True)
    c.rect(box_x + half_w, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + half_w + 6.0, ry + 5.3, "Report Generation Date:", size=7.2, bold=True, gray=0.20)
    c.text(box_x + half_w + 99.0, ry + 5.3, report_date, size=8.0)
    # Row 3: Document Status | Classification Source
    ry -= row_h
    c.rect(box_x, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + 6.0, ry + 5.3, "Verification Status:", size=7.2, bold=True, gray=0.20)
    c.text(box_x + 83.0, ry + 5.3, verification, size=7.8, bold=True)
    c.rect(box_x + half_w, ry, half_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + half_w + 6.0, ry + 5.3, "Severity Level:", size=7.2, bold=True, gray=0.20)
    c.text(box_x + half_w + 67.0, ry + 5.3, severity, size=7.8, bold=True)
    # Row 4: Source note
    ry -= row_h
    c.rect(box_x, ry, box_w, row_h, stroke_gray=0.25, line_width=0.55)
    c.text(box_x + 6.0, ry + 5.3, "Source:", size=7.2, bold=True, gray=0.20)
    c.text(
        box_x + 38.0, ry + 5.3,
        "Highway CCTV Video Analysis (YOLO26s + ByteTrack + Trajectory Verification)",
        size=7.4, gray=0.18,
    )
    del hdr_rows

    # ── OUTER BORDERED MAIN FORM FRAME (y = 684..46) ──────────────────────
    form_top = 684.0
    form_bot = 46.0
    c.rect(_LEFT, form_bot, _WIDTH, form_top - form_bot, stroke_gray=0.05, line_width=1.0)

    # ── SECTION B: ACCIDENT DETAILS (684..588) ────────────────────────────
    y = c.section_bar(form_top, "B. ACCIDENT DETAILS")
    mid_x = _LEFT + _WIDTH / 2.0
    half_form = _WIDTH / 2.0

    # Row 1: Accident Location (full width, 20 pt)
    y -= 20.0
    c.kv_cell(
        _LEFT, y, _WIDTH, 20.0,
        "ACCIDENT LOCATION",
        location or "Not available",
        value_size=8.0,
    )
    # Row 2: Road / Highway Name | Video-Relative Timestamp (20 pt)
    y -= 20.0
    c.kv_cell(
        _LEFT, y, half_form, 20.0,
        "ROAD / HIGHWAY NAME",
        road_name or "Not available",
        value_size=7.9,
    )
    c.kv_cell(
        mid_x, y, half_form, 20.0,
        "VIDEO-RELATIVE ACCIDENT TIMESTAMP (NOT WALL-CLOCK)",
        video_rel_ts or "Not available",
        value_size=7.0,
    )
    # Row 3: Classification | Vehicles Involved (20 pt)
    y -= 20.0
    c.kv_cell(
        _LEFT, y, half_form, 20.0,
        "ACCIDENT CLASSIFICATION",
        classification,
        value_size=8.0,
        value_bold=True,
    )
    c.kv_cell(
        mid_x, y, half_form, 20.0,
        "NUMBER OF VEHICLES INVOLVED (TRACKING-DERIVED)",
        str(len(track_ids)) if track_ids else "Not available",
        value_size=8.0,
        value_bold=True,
    )
    # Row 4: Severity | Verification Status (20 pt)
    y -= 20.0
    c.kv_cell(
        _LEFT, y, half_form, 20.0,
        "SEVERITY ASSESSMENT (APPARENT VISUAL)",
        severity,
        value_size=8.0,
        value_bold=True,
    )
    c.kv_cell(
        mid_x, y, half_form, 20.0,
        "VERIFICATION STATUS",
        verification,
        value_size=8.0,
        value_bold=True,
    )

    # ── SECTION C: ACCIDENT TYPE — CHECKBOX CLASSIFICATION (588..510) ─────
    checked_boxes, collision_status = _collision_checkbox_state(
        accident_type, verification
    )
    y = c.section_bar(
        y,
        "C. ACCIDENT TYPE  --  CHECKBOX CLASSIFICATION",
        right_note=f"Status: {collision_status}",
    )
    cb_box_h = 62.0
    cb_bot = y - cb_box_h
    c.rect(_LEFT, cb_bot, _WIDTH, cb_box_h, stroke_gray=0.35, line_width=0.5)

    col_w = _WIDTH / 3.0
    row1_y = y - 16.5
    row2_y = y - 33.5
    row3_y = y - 50.5

    cb_items_row1 = ["T-bone collision", "Rear-end collision", "Head-on collision"]
    cb_items_row2 = ["Sideswipe collision", "Single-vehicle accident", "Rollover"]
    for idx, label in enumerate(cb_items_row1):
        c.checkbox(
            _LEFT + 10.0 + idx * col_w, row1_y, label,
            checked=(label in checked_boxes),
        )
    for idx, label in enumerate(cb_items_row2):
        c.checkbox(
            _LEFT + 10.0 + idx * col_w, row2_y, label,
            checked=(label in checked_boxes),
        )
    c.checkbox(_LEFT + 10.0, row3_y, "Run-off-road accident", checked=False)
    other_x = _LEFT + 10.0 + col_w
    c.checkbox(other_x, row3_y, "Other (specify:", checked=False)
    c.line(other_x + 71.0, row3_y + 1.0, _RIGHT - 18.0, row3_y + 1.0, gray=0.35, width=0.55)
    c.text(_RIGHT - 15.0, row3_y + 1.5, ")", size=7.6, gray=0.05)

    y = cb_bot

    # ── SECTION D: VEHICLE DETAILS (510..406) ─────────────────────────────
    y = c.section_bar(
        y,
        "D. VEHICLE DETAILS",
        right_note="Tracking IDs are NOT vehicle registration numbers",
    )
    tbl_h = 84.0
    tbl_bot = y - tbl_h
    col_widths = (70.0, 92.0, 115.0, _WIDTH - 277.0)
    headers = ("Vehicle", "Tracking ID", "Vehicle Class", "Registration Number")
    hdr_rh = 16.0
    c.rect(_LEFT, y - hdr_rh, _WIDTH, hdr_rh, fill_gray=0.22, stroke_gray=0.10, line_width=0.6)
    cx = _LEFT
    for h_label, cw in zip(headers, col_widths):
        c.text(cx + 6.0, y - 11.2, h_label, size=7.5, bold=True, gray=1.0)
        cx += cw

    # Show real involved vehicles; cap rows strictly to keep 1-page layout.
    body_h = tbl_h - hdr_rh  # 68 pt
    display_rows: List[Tuple[str, str, str, str]] = []
    if not track_ids:
        display_rows.append(("Vehicle 1", "Not available", "Not available", ""))
        display_rows.append(("Vehicle 2", "Not available", "Not available", ""))
    elif len(track_ids) == 1:
        tid = track_ids[0]
        vcls = _pdf_text(
            vehicle_classes.get(tid) or vehicle_classes.get(str(tid)) or "Not available"
        )
        display_rows.append(("Vehicle 1", str(tid), vcls, ""))
        display_rows.append(("Vehicle 2", "--", "--", ""))
    elif len(track_ids) <= 4:
        for i, tid in enumerate(track_ids, start=1):
            vcls = _pdf_text(
                vehicle_classes.get(tid) or vehicle_classes.get(str(tid)) or "Not available"
            )
            display_rows.append((f"Vehicle {i}", str(tid), vcls, ""))
    else:
        for i, tid in enumerate(track_ids[:3], start=1):
            vcls = _pdf_text(
                vehicle_classes.get(tid) or vehicle_classes.get(str(tid)) or "Not available"
            )
            display_rows.append((f"Vehicle {i}", str(tid), vcls, ""))
        extra = ", ".join(str(t) for t in track_ids[3:])
        display_rows.append(("Additional", _truncate_lines(extra, 18, 1)[0], "See video", ""))

    drh = body_h / len(display_rows)
    ry = y - hdr_rh
    for r_vals in display_rows:
        ry -= drh
        cx = _LEFT
        for col_idx, (val, cw) in enumerate(zip(r_vals, col_widths)):
            c.rect(cx, ry, cw, drh, stroke_gray=0.35, line_width=0.5)
            if val:
                c.text(
                    cx + 6.0,
                    ry + (drh - 7.5) / 2.0 + 1.0,
                    val,
                    size=7.9,
                    bold=(col_idx == 0),
                )
            elif col_idx == 3:
                c.line(cx + 8.0, ry + 5.0, cx + cw - 10.0, ry + 5.0, gray=0.55, width=0.45)
            cx += cw

    y = tbl_bot

    # ── SECTION E: CCTV ANALYSIS AND FINDINGS (406..304) ──────────────────
    y = c.section_bar(
        y,
        "E. CCTV ANALYSIS AND FINDINGS",
        right_note="Plain-language summary of observed evidence",
    )
    findings_h = 86.0
    findings_bot = y - findings_h
    c.rect(_LEFT, findings_bot, _WIDTH, findings_h, stroke_gray=0.35, line_width=0.5)

    findings_text = _build_plain_findings(
        report_data,
        accident_type,
        track_ids,
        vehicle_classes,
        verification,
        severity,
        video_rel_ts,
    )
    f_lines = _truncate_lines(findings_text, max_chars=116, max_lines=6)
    f_cursor = y - 13.5
    for line in f_lines:
        c.text(_LEFT + 7.0, f_cursor, line, size=8.0, gray=0.08)
        f_cursor -= 12.2

    y = findings_bot

    # ── SECTION F: CCTV EVIDENCE REFERENCES (304..246) ────────────────────
    y = c.section_bar(y, "F. CCTV EVIDENCE REFERENCES")
    # Row 1: Original | Annotated (21 pt)
    y -= 21.0
    c.kv_cell(
        _LEFT, y, half_form, 21.0,
        "ORIGINAL CCTV VIDEO REFERENCE",
        orig_ref,
        value_size=7.0,
    )
    c.kv_cell(
        mid_x, y, half_form, 21.0,
        "ANNOTATED VIDEO REFERENCE",
        ann_ref,
        value_size=7.0,
    )
    # Row 2: Video-Relative Timestamp | CCTV Camera ID (21 pt)
    y -= 21.0
    c.kv_cell(
        _LEFT, y, half_form, 21.0,
        "VIDEO-RELATIVE ACCIDENT TIMESTAMP (NOT WALL-CLOCK)",
        video_rel_ts or "Not available",
        value_size=7.0,
    )
    c.kv_cell(
        mid_x, y, half_form, 21.0,
        "CCTV CAMERA ID",
        camera_id,
        value_size=7.9,
        value_bold=True,
    )

    # ── SECTION G: POLICE INVESTIGATION DETAILS (246..46) ─────────────────
    y = c.section_bar(
        y,
        "G. POLICE INVESTIGATION DETAILS",
        right_note="To be completed manually by investigating authority",
    )
    # 3 blank two-column rows (20 pt each = 60 pt)
    y -= 20.0
    c.kv_cell(_LEFT, y, half_form, 20.0, "INJURY / FATALITY DETAILS", "", blank_line=True)
    c.kv_cell(mid_x, y, half_form, 20.0, "CONTRIBUTING FACTORS", "", blank_line=True)
    y -= 20.0
    c.kv_cell(_LEFT, y, half_form, 20.0, "APPLICABLE LEGAL SECTIONS (IPC / BNS)", "", blank_line=True)
    c.kv_cell(mid_x, y, half_form, 20.0, "POLICE STATION", "", blank_line=True)
    y -= 20.0
    c.kv_cell(_LEFT, y, half_form, 20.0, "INVESTIGATING OFFICER NAME", "", blank_line=True)
    c.kv_cell(mid_x, y, half_form, 20.0, "RANK", "", blank_line=True)

    # Lined investigation remarks box + signature lines down to form_bot (46 pt)
    rem_h = y - form_bot
    c.rect(_LEFT, form_bot, _WIDTH, rem_h, stroke_gray=0.35, line_width=0.5)
    c.text(_LEFT + 6.0, y - 10.5, "INVESTIGATION REMARKS:", size=6.6, bold=True, gray=0.25)

    # Draw evenly spaced dashed writing lines (leaving bottom 32 pt for signatures).
    sig_top = form_bot + 34.0
    line_y = y - 24.0
    while line_y >= sig_top + 6.0:
        c.line(_LEFT + 8.0, line_y, _RIGHT - 8.0, line_y, gray=0.45, width=0.5, dash="2 2")
        line_y -= 17.0

    # Signature lines at bottom of Section G.
    sig_y = form_bot + 14.0
    c.line(_LEFT + 14.0, sig_y, _LEFT + 225.0, sig_y, gray=0.15, width=0.75)
    c.text(_LEFT + 14.0, sig_y - 9.0, "Investigating Officer Signature", size=6.8, bold=True, gray=0.22)

    c.line(_RIGHT - 210.0, sig_y, _RIGHT - 14.0, sig_y, gray=0.15, width=0.75)
    c.text(_RIGHT - 210.0, sig_y - 9.0, "Date & Police Station Stamp", size=6.8, bold=True, gray=0.22)

    # ── FOOTER / AI DISCLAIMER (below form_bot: y = 36..18) ───────────────
    c.centered_text(
        _PAGE_W / 2.0, 31.0,
        "AI-generated findings are supplementary evidence and do not constitute legal conclusions.",
        size=6.8, bold=True, gray=0.22,
    )
    c.centered_text(
        _PAGE_W / 2.0, 21.5,
        "All incident details must be verified by the investigating authority.",
        size=6.8, gray=0.28,
    )
    c.text(_RIGHT - 42.0, 21.5, "Page 1 of 1", size=6.4, gray=0.40)

    return c.stream_bytes()


def write_incident_report_pdf(
    markdown: str,
    output_dir: str | Path,
    incident_id: object,
    *,
    report_data: Any = None,
    evidence_files: Optional[Dict[str, object]] = None,
) -> Path:
    """Write one compact, single-page A4 police investigation report PDF."""
    if report_data is None and (not markdown or not markdown.strip()):
        raise ValueError("Cannot generate a PDF from an empty incident report.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"Police_Investigation_Form_{sanitize_filename_component(incident_id)}.pdf"
    )
    pdf_path = out_dir / filename

    stream = _render_single_page(report_data, str(incident_id), evidence_files)

    # PDF object layout:
    # 1 regular font, 2 bold font, 3 pages tree, 4 catalog, 5 content, 6 page.
    objects: List[bytes] = [
        (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding >>"
        ),
        (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
            b"/Encoding /WinAnsiEncoding >>"
        ),
        b"<< /Type /Pages /Kids [6 0 R] /Count 1 >>",
        b"<< /Type /Catalog /Pages 3 0 R >>",
        (
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        ),
        (
            b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 "
            + f"{_PAGE_W:.2f} {_PAGE_H:.2f}".encode("ascii")
            + b"] /Resources << /Font << /F1 1 0 R /F2 2 0 R >> >> "
            + b"/Contents 5 0 R >>"
        ),
    ]

    header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    offsets = [0]
    output = bytearray(header)
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(b"xref\n0 " + str(len(objects) + 1).encode("ascii") + b"\n")
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        b"trailer\n<< /Size "
        + str(len(objects) + 1).encode("ascii")
        + b" /Root 4 0 R >>\nstartxref\n"
        + str(xref_offset).encode("ascii")
        + b"\n%%EOF\n"
    )

    pdf_path.write_bytes(bytes(output))
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise OSError(f"Failed to write incident report PDF: {pdf_path}")
    return pdf_path
