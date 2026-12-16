"""
Event-layer overlays for the demo clip renderer (:mod:`src.run_demo`).

The demo clip shows tracking (names, numbers, speeds, minimap). This module
adds what the pipeline actually produces on top of tracking: the detected
events. It reads the StatsBomb-shaped export written by :mod:`src.events`
(``output/events/{slug}_events.json``) and draws, per frame:

* pass arrows on the grass (projected through the camera matrix) and on the
  minimap, fading out after the pass;
* an event feed ("PASS  #15 B. Kopitovic -> #72 A. Babic") that keeps the
  last few events on screen;
* a possession bar and pass counts, accumulated from kickoff up to the
  current frame.

Everything here is pure NumPy / OpenCV / Pillow so it can be unit-tested
without a GPU, model weights or match video.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PITCH_L, PITCH_W = 105.0, 68.0
SB_L, SB_W = 120.0, 80.0

# Event types shown in the feed, with their on-screen verb.
FEED_LABELS = {
    "Pass": "PASS",
    "Shot": "SHOT",
    "Ball Recovery": "WON BALL",
}

# A gap between consecutive events longer than this is treated as dead time
# (ball out, stoppage, replay) and does not count toward either team's
# possession.
POSSESSION_MAX_GAP_SEC = 10.0


# ── Fonts ────────────────────────────────────────────────────────────────────

_FONT_CACHE: dict[tuple, ImageFont.ImageFont] = {}
_FONT_PATHS = {
    True: ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
           "/Library/Fonts/Arial Bold.ttf"],
    False: ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial.ttf"],
}


def load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    key = (size, bold)
    if key not in _FONT_CACHE:
        for path in _FONT_PATHS[bold]:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def bgr_to_rgb(c) -> tuple:
    return (int(c[2]), int(c[1]), int(c[0]))


def readable_on(rgb) -> tuple:
    """Black or white, whichever reads better on ``rgb``."""
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (0, 0, 0) if lum > 140 else (255, 255, 255)


def lighten(rgb, t: float = 0.45) -> tuple:
    """Blend toward white, so dark team colours stay legible on a dark panel."""
    return tuple(int(v + (255 - v) * t) for v in rgb)


# ── Label formatting and placement ───────────────────────────────────────────

def format_player_label(name: Optional[str], jersey_no: Optional[int],
                        is_referee: bool = False) -> Optional[str]:
    """``("A.Babic", 72)`` -> ``"#72 A. Babic"``; referees -> ``"Ref"``."""
    if is_referee:
        return "Ref"
    if name and name.startswith("#"):      # export names unlabeled players "#15"
        name = None
    if not name:
        return f"#{jersey_no}" if jersey_no is not None else None
    # "A.Babic" and "N.A.Cordoba" -> "A. Babic", "N.A. Cordoba"
    parts = name.replace(". ", ".").split(".")
    if len(parts) > 1:
        name = ".".join(parts[:-1]) + ". " + parts[-1].strip()
    return f"#{jersey_no} {name}" if jersey_no is not None else name


def _overlaps(a, b, margin: int = 2) -> bool:
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0]
                or a[3] + margin <= b[1] or b[3] + margin <= a[1])


class LabelPlacer:
    """Greedy collision avoidance for name badges within one frame.

    Badges are placed in the order they are requested; a badge that would
    overlap an earlier one is nudged upward (then downward) in small steps.
    Call :meth:`reset` at the start of every frame.
    """

    def __init__(self, step: int = 4, max_shift: int = 60):
        self.step = step
        self.max_shift = max_shift
        self.placed: list[tuple] = []

    def reset(self) -> None:
        self.placed = []

    def place(self, rect: tuple) -> tuple:
        """Return ``(dx, dy)`` to apply to ``rect`` (x1, y1, x2, y2)."""
        for shift in range(0, self.max_shift + 1, self.step):
            for dy in ((-shift, shift) if shift else (0,)):
                cand = (rect[0], rect[1] + dy, rect[2], rect[3] + dy)
                if not any(_overlaps(cand, p) for p in self.placed):
                    self.placed.append(cand)
                    return 0, dy
        self.placed.append(rect)
        return 0, 0


# ── Events ───────────────────────────────────────────────────────────────────

@dataclass
class DemoEvent:
    frame: int
    type: str
    team: int
    player: str
    jersey: Optional[int]
    start_xy: tuple            # native pitch metres, origin at a corner
    end_xy: Optional[tuple]
    recipient: Optional[str] = None
    recipient_jersey: Optional[int] = None
    outcome: Optional[str] = None
    possession_team: Optional[int] = None


def _sb_to_native(xy) -> np.ndarray:
    return np.array([xy[0] / SB_L * PITCH_L, xy[1] / SB_W * PITCH_W])


def _team_flips(records: list) -> dict:
    """Per team: was the export's ``location`` mirrored (team attacks
    right-to-left)? Inferred by comparing ``location`` to ``pitch_xy``."""
    flips: dict[int, bool] = {}
    for r in records:
        team = r.get("team", {}).get("id")
        if team is None or team in flips or "pitch_xy" not in r:
            continue
        native = np.array(r["pitch_xy"], dtype=float)
        loc = _sb_to_native(r["location"])
        mirrored = np.array([PITCH_L, PITCH_W]) - loc
        flips[int(team)] = (np.linalg.norm(mirrored - native)
                            < np.linalg.norm(loc - native))
    return flips


def _player(rec: Optional[dict]) -> tuple:
    if not rec:
        return None, None
    name = rec.get("name")
    if name and (name.startswith("track-") or name.startswith("player-m")):
        name = None          # unidentified fragment: show nothing rather than an id
    return name, rec.get("jersey_number")


def parse_events(records: list, team_map: Optional[dict] = None) -> list:
    """StatsBomb-shaped export records -> :class:`DemoEvent` list, sorted by
    frame. ``team_map`` maps the export's team ids to the demo's team ids
    (0 = home colour, 1 = away colour)."""
    team_map = team_map or {}
    flips = _team_flips(records)
    out = []
    for r in records:
        etype = r.get("type", {}).get("name")
        if etype not in ("Pass", "Shot", "Ball Recovery", "Carry"):
            continue
        if "frame" not in r or "pitch_xy" not in r:
            continue
        raw_team = int(r["team"]["id"])
        team = int(team_map.get(raw_team, raw_team))
        start = tuple(float(v) for v in r["pitch_xy"])
        end = None
        name, jersey = _player(r.get("player"))
        rname = rjersey = outcome = None
        if etype == "Pass":
            p = r.get("pass", {})
            # ``length`` and ``angle`` are computed from native metres before
            # the attack-direction flip, so they give the native end point.
            length_m = float(p.get("length", 0.0)) / SB_L * PITCH_L
            ang = float(p.get("angle", 0.0))
            end = (start[0] + length_m * np.cos(ang),
                   start[1] + length_m * np.sin(ang))
            rname, rjersey = _player(p.get("recipient"))
            outcome = (p.get("outcome") or {}).get("name", "Complete")
        elif etype in ("Carry", "Shot"):
            key = "carry" if etype == "Carry" else "shot"
            end_sb = r.get(key, {}).get("end_location")
            if end_sb is not None:
                e = _sb_to_native(end_sb)
                if flips.get(raw_team):
                    e = np.array([PITCH_L, PITCH_W]) - e
                end = (float(e[0]), float(e[1]))
            if etype == "Shot":
                outcome = (r["shot"].get("outcome") or {}).get("name")
        ptm = r.get("possession_team", {}).get("id")
        out.append(DemoEvent(
            frame=int(r["frame"]), type=etype, team=team, player=name,
            jersey=jersey, start_xy=start, end_xy=end, recipient=rname,
            recipient_jersey=rjersey, outcome=outcome,
            possession_team=(int(team_map.get(int(ptm), int(ptm)))
                             if ptm is not None else None)))
    out.sort(key=lambda e: e.frame)
    return out


def load_events(path: Path, team_map: Optional[dict] = None) -> list:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = raw["events"] if isinstance(raw, dict) and "events" in raw else raw
    return parse_events(records, team_map)


def pass_windows(events: list, fps: float, window_sec: float = 15.0,
                 top: int = 10) -> list:
    """The ``top`` non-overlapping windows with the most passes, as
    ``(start_frame, n_passes, n_complete)``. Used to pick a demo clip."""
    frames = np.array([e.frame for e in events if e.type == "Pass"])
    complete = np.array([e.outcome == "Complete" for e in events
                         if e.type == "Pass"])
    if frames.size == 0:
        return []
    w = int(window_sec * fps)
    cands = []
    for f0 in frames:
        m = (frames >= f0) & (frames < f0 + w)
        cands.append((int(f0), int(m.sum()), int((m & complete).sum())))
    cands.sort(key=lambda c: (-c[2], -c[1], c[0]))
    picked = []
    for c in cands:
        if all(abs(c[0] - p[0]) >= w for p in picked):
            picked.append(c)
        if len(picked) == top:
            break
    return picked


# ── Geometry ─────────────────────────────────────────────────────────────────

def pitch_to_image(P: np.ndarray, xy) -> Optional[tuple]:
    """Native pitch metres -> image pixels via a PnLCalib-convention 3x4 P."""
    p = P @ np.array([xy[0] - PITCH_L / 2, xy[1] - PITCH_W / 2, 0.0, 1.0])
    if p[2] <= 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def fade_alpha(age_frames: float, hold_frames: float, fade_frames: float) -> float:
    """1.0 while ``age <= hold``, then linear fade to 0 over ``fade``."""
    if age_frames < 0:
        return 0.0
    if age_frames <= hold_frames:
        return 1.0
    return float(max(0.0, 1.0 - (age_frames - hold_frames) / max(fade_frames, 1)))


def _arrow_head(img: np.ndarray, tip, prev, color, size: int) -> None:
    """Filled arrowhead at ``tip`` pointing away from ``prev`` (fixed pixel
    size, unlike ``cv2.arrowedLine`` whose tip scales with the segment)."""
    tip = np.asarray(tip, float)
    d = tip - np.asarray(prev, float)
    n = np.linalg.norm(d)
    if n < 1e-6:
        return
    d /= n
    perp = np.array([-d[1], d[0]])
    base = tip - d * size
    tri = np.array([tip, base + perp * size * 0.55, base - perp * size * 0.55], np.int32)
    cv2.fillPoly(img, [tri], color, cv2.LINE_AA)
    cv2.polylines(img, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)


# ── Overlay ──────────────────────────────────────────────────────────────────

class EventOverlay:
    """Draws the event layer for one clip. Construct once, call the
    ``draw_*`` methods per frame with the absolute video frame index."""

    def __init__(self, events: list, fps: float, team_colors: dict,
                 team_names: dict, feed_size: int = 4,
                 arrow_hold_sec: float = 1.2, arrow_fade_sec: float = 1.0,
                 feed_hold_sec: float = 5.0, roster: Optional[dict] = None):
        self.events = events
        # (team, shirt number) -> display name, so the feed spells players
        # the same way as the on-pitch badges.
        self.roster = roster or {}
        self.fps = fps
        self.team_colors = team_colors
        self.team_names = team_names
        self.feed_size = feed_size
        self.arrow_hold = arrow_hold_sec * fps
        self.arrow_fade = arrow_fade_sec * fps
        self.feed_hold = feed_hold_sec * fps
        self._frames = np.array([e.frame for e in events], dtype=np.int64)

    # -- queries ------------------------------------------------------------

    def _upto(self, abs_frame: int) -> int:
        return int(np.searchsorted(self._frames, abs_frame, side="right"))

    def recent(self, abs_frame: int, types=("Pass",), within: float = None) -> list:
        """Events of ``types`` at or before ``abs_frame``, newest last, with
        their age in frames, no older than ``within`` frames."""
        within = self.arrow_hold + self.arrow_fade if within is None else within
        n = self._upto(abs_frame)
        out = []
        for e in self.events[:n][::-1]:
            age = abs_frame - e.frame
            if age > within:
                break
            if e.type in types:
                out.append((e, age))
        return out[::-1]

    def feed(self, abs_frame: int) -> list:
        items = self.recent(abs_frame, types=tuple(FEED_LABELS),
                            within=self.feed_hold + self.arrow_fade)
        return items[-self.feed_size:]

    def stats(self, abs_frame: int) -> dict:
        """Possession share and pass counts from the first event up to
        ``abs_frame``. Possession is time-weighted by ``possession_team``
        between consecutive events, skipping dead-time gaps."""
        n = self._upto(abs_frame)
        poss = {0: 0.0, 1: 0.0}
        passes = {0: 0, 1: 0}
        max_gap = POSSESSION_MAX_GAP_SEC * self.fps
        evs = self.events[:n]
        for i, e in enumerate(evs):
            if e.type == "Pass" and e.team in passes:
                passes[e.team] += 1
            nxt = evs[i + 1].frame if i + 1 < len(evs) else abs_frame
            gap = nxt - e.frame
            if e.possession_team in poss and 0 < gap <= max_gap:
                poss[e.possession_team] += gap
        total = poss[0] + poss[1]
        share = ({k: v / total for k, v in poss.items()} if total > 0
                 else {0: 0.5, 1: 0.5})
        return {"possession": share, "passes": passes}

    # -- drawing --------------------------------------------------------------

    def draw_pass_arrows(self, frame: np.ndarray, P: Optional[np.ndarray],
                         abs_frame: int) -> None:
        """Pass arrows on the grass, projected through the camera matrix."""
        if P is None:
            return
        h, w = frame.shape[:2]
        for e, age in self.recent(abs_frame):
            if e.end_xy is None:
                continue
            a = fade_alpha(age, self.arrow_hold, self.arrow_fade)
            if a <= 0:
                continue
            # Grow the arrow over the first few frames so it reads as motion.
            grow = min(1.0, (age + 1) / max(1.0, 0.25 * self.fps))
            sx, sy = e.start_xy
            ex = sx + (e.end_xy[0] - sx) * grow
            ey = sy + (e.end_xy[1] - sy) * grow
            pts = []
            for t in np.linspace(0, 1, 24):
                ip = pitch_to_image(P, (sx + (ex - sx) * t, sy + (ey - sy) * t))
                if ip is None or not (-w <= ip[0] <= 2 * w and -h <= ip[1] <= 2 * h):
                    pts = []
                    break
                pts.append(ip)
            if len(pts) < 2:
                continue
            color = self.team_colors.get(e.team, (255, 255, 255))
            dashed = e.outcome not in (None, "Complete")
            layer = frame.copy()
            poly = np.array(pts, np.int32)
            if dashed:
                for i in range(0, len(poly) - 1, 2):
                    cv2.line(layer, tuple(poly[i]), tuple(poly[i + 1]), (0, 0, 0), 7, cv2.LINE_AA)
                    cv2.line(layer, tuple(poly[i]), tuple(poly[i + 1]), color, 4, cv2.LINE_AA)
            else:
                cv2.polylines(layer, [poly], False, (0, 0, 0), 7, cv2.LINE_AA)
                cv2.polylines(layer, [poly], False, color, 4, cv2.LINE_AA)
            _arrow_head(layer, poly[-1], poly[max(0, len(poly) - 4)], color,
                        size=max(10, int(22 * h / 1080)))
            cv2.circle(layer, tuple(poly[0]), 7, color, -1, cv2.LINE_AA)
            cv2.circle(layer, tuple(poly[0]), 7, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.addWeighted(layer, a, frame, 1 - a, 0, dst=frame)

    def minimap_arrows(self, abs_frame: int) -> list:
        """``[(start_xy, end_xy, team, alpha, dashed)]`` for the minimap."""
        out = []
        for e, age in self.recent(abs_frame):
            if e.end_xy is None:
                continue
            a = fade_alpha(age, self.arrow_hold, self.arrow_fade)
            if a > 0:
                out.append((e.start_xy, e.end_xy, e.team, a,
                            e.outcome not in (None, "Complete")))
        return out

    def _name(self, team: int, name: Optional[str], jersey: Optional[int]):
        if jersey is not None and (team, jersey) in self.roster:
            name = self.roster[(team, jersey)]
        return format_player_label(name, jersey)

    def _feed_text(self, e: DemoEvent) -> str:
        who = self._name(e.team, e.player, e.jersey) or self.team_names.get(e.team, "")
        verb = FEED_LABELS[e.type]
        if e.type == "Pass":
            to = self._name(e.team, e.recipient, e.recipient_jersey)
            if e.outcome not in (None, "Complete"):
                return f"{verb}  {who}  (lost)"
            return f"{verb}  {who}  >  {to}" if to else f"{verb}  {who}"
        if e.type == "Shot" and e.outcome:
            return f"{verb}  {who}  ({e.outcome.lower()})"
        return f"{verb}  {who}"

    def draw_hud(self, frame: np.ndarray, abs_frame: int,
                 anchor: str = "top-right", scale: float = 1.0) -> None:
        """Possession bar, pass counts and the event feed in one panel."""
        h, w = frame.shape[:2]
        s = scale * h / 1080.0
        pad = int(14 * s)
        panel_w = int(470 * s)
        row_h = int(34 * s)
        bar_h = int(26 * s)
        f_title = load_font(max(10, int(20 * s)), bold=True)
        f_row = load_font(max(10, int(19 * s)), bold=False)
        f_bar = load_font(max(10, int(17 * s)), bold=True)

        st = self.stats(abs_frame)
        feed = self.feed(abs_frame)
        panel_h = pad * 3 + bar_h + int(26 * s) + max(1, self.feed_size) * row_h
        x0 = w - panel_w - int(24 * s) if anchor.endswith("right") else int(24 * s)
        y0 = int(24 * s)

        # Translucent dark panel.
        roi = frame[y0:y0 + panel_h, x0:x0 + panel_w]
        dark = np.zeros_like(roi)
        frame[y0:y0 + panel_h, x0:x0 + panel_w] = cv2.addWeighted(roi, 0.4, dark, 0.6, 0)

        img = Image.fromarray(cv2.cvtColor(frame[y0:y0 + panel_h, x0:x0 + panel_w],
                                           cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        c0 = bgr_to_rgb(self.team_colors.get(0, (255, 255, 255)))
        c1 = bgr_to_rgb(self.team_colors.get(1, (255, 255, 255)))
        n0 = self.team_names.get(0, "Home")
        n1 = self.team_names.get(1, "Away")

        # Possession bar.
        bx0, by0, bx1 = pad, pad, panel_w - pad
        share0 = st["possession"][0]
        split = bx0 + int((bx1 - bx0) * share0)
        d.rectangle([bx0, by0, split, by0 + bar_h], fill=c0)
        d.rectangle([split, by0, bx1, by0 + bar_h], fill=c1)
        p0 = f"{n0}  {round(100 * share0)}%"
        p1 = f"{round(100 * (1 - share0))}%  {n1}"
        ty = by0 + (bar_h - f_bar.size) // 2 - 1
        d.text((bx0 + int(8 * s), ty), p0, font=f_bar, fill=readable_on(c0))
        tw = d.textlength(p1, font=f_bar)
        d.text((bx1 - int(8 * s) - tw, ty), p1, font=f_bar, fill=readable_on(c1))

        # Caption under the bar.
        cy = by0 + bar_h + int(6 * s)
        cap = f"Possession   |   Passes {st['passes'][0]} - {st['passes'][1]}"
        d.text((bx0, cy), cap, font=f_row, fill=(220, 220, 220))

        # Event feed, newest at the bottom, fading out.
        fy = cy + int(26 * s) + pad
        for i, (e, age) in enumerate(feed):
            a = fade_alpha(age, self.feed_hold, self.arrow_fade)
            col = lighten(bgr_to_rgb(self.team_colors.get(e.team, (255, 255, 255))))
            col = tuple(int(v * a + 40 * (1 - a)) for v in col)
            white = tuple(int(255 * a + 40 * (1 - a)) for _ in range(3))
            ry = fy + i * row_h
            d.rectangle([bx0, ry + int(4 * s), bx0 + int(6 * s), ry + row_h - int(6 * s)], fill=col)
            text = self._feed_text(e)
            verb, _, rest = text.partition("  ")
            d.text((bx0 + int(16 * s), ry + int(4 * s)), verb, font=f_title, fill=col)
            vx = bx0 + int(16 * s) + d.textlength(verb + " ", font=f_title) + int(6 * s)
            d.text((vx, ry + int(5 * s)), rest.strip(), font=f_row, fill=white)

        frame[y0:y0 + panel_h, x0:x0 + panel_w] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_minimap_arrows(mm: np.ndarray, arrows: list, team_colors: dict,
                        to_px) -> None:
    """Draw ``minimap_arrows`` output onto a minimap image. ``to_px`` maps
    native pitch metres to minimap pixel coordinates."""
    for start, end, team, a, dashed in arrows:
        layer = mm.copy()
        p0, p1 = to_px(*start), to_px(*end)
        color = team_colors.get(team, (255, 255, 255))
        if dashed:
            n = 8
            for i in range(0, n, 2):
                q0 = (int(p0[0] + (p1[0] - p0[0]) * i / n), int(p0[1] + (p1[1] - p0[1]) * i / n))
                q1 = (int(p0[0] + (p1[0] - p0[0]) * (i + 1) / n), int(p0[1] + (p1[1] - p0[1]) * (i + 1) / n))
                cv2.line(layer, q0, q1, color, 2, cv2.LINE_AA)
        else:
            cv2.arrowedLine(layer, p0, p1, color, 2, cv2.LINE_AA, tipLength=0.18)
        cv2.addWeighted(layer, a, mm, 1 - a, 0, dst=mm)


def line_color(render_sec: float, flash_sec: float,
               accent=(255, 220, 0), base=(255, 255, 255)) -> tuple:
    """Pitch-line colour: ``accent`` for the first ``flash_sec`` seconds, then
    a one-second blend to ``base``, so a viewer notices the projected model
    once and then it stays out of the way."""
    if flash_sec <= 0 or render_sec >= flash_sec + 1.0:
        return base
    t = 0.0 if render_sec <= flash_sec else render_sec - flash_sec
    return tuple(int(a * (1 - t) + b * t) for a, b in zip(accent, base))
