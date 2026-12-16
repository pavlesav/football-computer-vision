"""Event layer for the demo clip: parsing the export, stats, labels."""
import numpy as np
import pytest

from src.demo_overlays import (DemoEvent, EventOverlay, LabelPlacer,
                               fade_alpha, format_player_label, line_color,
                               parse_events, pass_windows, pitch_to_image)

COLORS = {0: (255, 50, 50), 1: (0, 220, 255)}


def _sb(xy):
    return [xy[0] / 105 * 120, xy[1] / 68 * 80]


def _pass_record(frame, team, start, end, flip=False, recipient=None, outcome=None):
    dx, dy = end[0] - start[0], end[1] - start[1]
    loc = _sb(start)
    end_sb = _sb(end)
    if flip:
        loc = [120 - loc[0], 80 - loc[1]]
        end_sb = [120 - end_sb[0], 80 - end_sb[1]]
    p = {"length": float(np.hypot(dx, dy)) / 105 * 120,
         "angle": float(np.arctan2(dy, dx)), "end_location": end_sb}
    if recipient:
        p["recipient"] = recipient
    if outcome:
        p["outcome"] = {"name": outcome}
    return {"type": {"name": "Pass"}, "frame": frame, "team": {"id": team},
            "possession_team": {"id": team}, "player": {"name": "#15", "jersey_number": 15},
            "location": loc, "pitch_xy": list(start), "pass": p}


def test_labels_put_the_number_first_and_space_the_initial():
    assert format_player_label("A.Babic", 72) == "#72 A. Babic"
    assert format_player_label("N.A.Cordoba", 28) == "#28 N.A. Cordoba"
    assert format_player_label("B. Kopitovic", 15) == "#15 B. Kopitovic"
    assert format_player_label("Sudija", None, is_referee=True) == "Ref"
    assert format_player_label("#9", 9) == "#9"
    assert format_player_label(None, None) is None


def test_label_placer_moves_an_overlapping_badge():
    placer = LabelPlacer()
    assert placer.place((100, 100, 200, 120)) == (0, 0)
    _, dy = placer.place((150, 105, 250, 125))
    assert dy != 0
    assert placer.place((400, 100, 500, 120)) == (0, 0)


def test_pass_end_point_is_recovered_in_native_metres_for_both_directions():
    recs = [_pass_record(100, 0, (30.0, 20.0), (45.0, 30.0)),
            _pass_record(200, 1, (80.0, 50.0), (60.0, 40.0), flip=True)]
    evs = parse_events(recs)
    np.testing.assert_allclose(evs[0].end_xy, (45.0, 30.0), atol=1e-6)
    np.testing.assert_allclose(evs[1].end_xy, (60.0, 40.0), atol=1e-6)


def test_team_map_swaps_colours():
    evs = parse_events([_pass_record(100, 0, (30, 20), (40, 20))], team_map={0: 1, 1: 0})
    assert evs[0].team == 1 and evs[0].possession_team == 1


def test_unidentified_fragments_get_no_name():
    rec = _pass_record(100, 0, (30, 20), (40, 20),
                       recipient={"id": 5, "name": "track-512"})
    assert parse_events([rec])[0].recipient is None


def test_possession_is_time_weighted_and_skips_dead_time():
    fps = 25.0
    evs = [DemoEvent(0, "Pass", 0, "a", 1, (0, 0), (1, 1), possession_team=0),
           DemoEvent(75, "Pass", 1, "b", 2, (0, 0), (1, 1), possession_team=1),
           DemoEvent(100, "Pass", 1, "b", 2, (0, 0), (1, 1), possession_team=1),
           DemoEvent(10_000, "Pass", 0, "a", 1, (0, 0), (1, 1), possession_team=0)]
    ov = EventOverlay(evs, fps, COLORS, {0: "A", 1: "B"})
    st = ov.stats(150)
    # team 0 held it 75 frames, team 1 for 25 + 50 frames up to frame 150.
    assert st["possession"][0] == pytest.approx(0.5)
    assert st["passes"] == {0: 1, 1: 2}
    # The long gap before frame 10 000 is dead time: it counts for nobody,
    # so team 1 keeps only its 25 frames between its two passes.
    assert ov.stats(10_000)["possession"][0] == pytest.approx(75 / 100)
    assert ov.stats(10_000)["passes"] == {0: 2, 1: 2}


def test_feed_shows_only_recent_events():
    evs = [DemoEvent(f, "Pass", 0, "a", 1, (0, 0), (1, 1), possession_team=0)
           for f in (0, 30, 60, 90, 120, 150)]
    ov = EventOverlay(evs, 25.0, COLORS, {0: "A", 1: "B"}, feed_size=4)
    items = ov.feed(150)
    assert [e.frame for e, _ in items] == [60, 90, 120, 150]
    assert ov.feed(1000) == []
    assert ov.feed(10)[-1][0].frame == 0


def test_pass_windows_ranks_by_completed_passes():
    evs = [DemoEvent(f, "Pass", 0, "a", 1, (0, 0), (1, 1), outcome="Complete")
           for f in (1000, 1050, 1100, 1150)]
    evs += [DemoEvent(5000, "Pass", 0, "a", 1, (0, 0), (1, 1), outcome="Incomplete")]
    best = pass_windows(evs, 25.0, window_sec=15.0)
    assert best[0] == (1000, 4, 4)


def test_fades_and_line_flash():
    assert fade_alpha(10, 30, 25) == 1.0
    assert fade_alpha(55, 30, 25) == 0.0
    assert 0 < fade_alpha(40, 30, 25) < 1
    assert line_color(0.5, 2.0) == (255, 220, 0)
    assert line_color(5.0, 2.0) == (255, 255, 255)


def test_pitch_to_image_inverts_the_ground_homography():
    P = np.zeros((3, 4)); P[0, 0] = P[1, 1] = P[2, 3] = 1.0
    assert pitch_to_image(P, (52.5, 34.0)) == (0.0, 0.0)


def test_hud_and_arrows_draw_without_error():
    evs = [DemoEvent(90, "Pass", 0, "A.Babic", 72, (40, 30), (55, 40), "B. Kopitovic", 15, "Complete", 0)]
    ov = EventOverlay(evs, 25.0, COLORS, {0: "SUT", 1: "MLD"})
    frame = np.zeros((1080, 1920, 3), np.uint8)
    P = np.array([[20.0, 0, 0, 960], [0, 10.0, 0, 540], [0, 0, 0, 1.0]])
    ov.draw_pass_arrows(frame, P, 100)
    ov.draw_hud(frame, 100)
    assert frame.any()
