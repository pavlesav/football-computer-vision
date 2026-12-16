"""Scoreboard oracle: banner parsing, misread filtering and goal derivation."""
from src.score_ocr import _majority_filter, _parse_banner, derive_goals

PERIODS = {"fps": 25.0, "first_half_start_frame": 1000,
           "second_half_start_frame": 100000}


def _reading(frame, home, away, source="scoreboard"):
    return {"frame": frame, "home": home, "away": away, "source": source}


def test_parse_banner_reads_two_lone_digits_left_to_right():
    tokens = [("GOAL", 300), ("SUTJESKA", 500), ("1", 900), ("0", 1000), ("MLADOST", 1200)]
    assert _parse_banner(tokens) == {"home": 1, "away": 0, "caption": "GOAL SUTJESKA MLADOST"}


def test_parse_banner_reads_a_joined_score_token():
    assert _parse_banner([("2-1", 900)]) == {"home": 2, "away": 1, "caption": ""}


def test_parse_banner_rejects_implausible_scores():
    assert _parse_banner([("1", 900), ("27", 1000)]) is None


def test_majority_filter_drops_an_isolated_misread():
    readings = [_reading(i * 250, 0, 0) for i in range(3)]
    readings += [_reading(750, 8, 0)]  # lone OCR error
    readings += [_reading(1000 + i * 250, 0, 0) for i in range(3)]
    kept = _majority_filter(readings)
    assert all((r["home"], r["away"]) == (0, 0) for r in kept)


def test_derive_goals_finds_one_goal_and_the_final_score():
    readings = [_reading(f, 0, 0) for f in (2000, 2250, 2500)]
    readings += [_reading(f, 1, 0) for f in (2750, 3000, 3250)]
    out = derive_goals(readings, PERIODS)
    assert out["final_score"] == {"home": 1, "away": 0}
    assert len(out["goals"]) == 1
    goal = out["goals"][0]
    assert goal["scorer_side"] == "home"
    # The tight bracket anchors to the last old-score reading.
    assert goal["anchor_frame"] == 2500
    assert goal["period"] == 1


def test_derive_goals_ignores_a_score_the_broadcast_later_reverts():
    # dec-mla case: the graphic briefly showed an extra goal, then went back.
    readings = [_reading(2000, 0, 0), _reading(2250, 0, 1)]
    readings += [_reading(f, 0, 0) for f in (2500, 2750, 3000, 3250)]
    out = derive_goals(readings, PERIODS)
    assert out["goals"] == []
    assert out["final_score"] == {"home": 0, "away": 0}
    assert len(out["reverted_steps"]) == 1


def test_derive_goals_drops_non_monotonic_jumps():
    readings = [_reading(2000, 0, 0), _reading(2250, 3, 0), _reading(2500, 0, 0)]
    out = derive_goals(readings, PERIODS)
    assert out["goals"] == []
    assert len(out["dropped_readings"]) == 1
