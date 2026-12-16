"""Event helpers and golden-set scoring."""
from src.events import Event, Touch, _to_sb, possession_spells
from src.golden_eval import score_passes


def test_statsbomb_coordinates_scale_105x68_metres_to_120x80():
    assert _to_sb((0.0, 0.0)) == [0.0, 0.0]
    assert _to_sb((105.0, 68.0)) == [120.0, 80.0]
    assert _to_sb((52.5, 34.0)) == [60.0, 40.0]


def _touch(team, f0, f1, tid=1):
    return Touch(track_id=tid, team=team, f_start=f0, f_end=f1,
                 xy_start=(0, 0), xy_end=(0, 0))


def test_possession_spells_group_consecutive_same_team_touches():
    touches = [_touch(0, 0, 10), _touch(0, 20, 30), _touch(1, 40, 45), _touch(0, 50, 200)]
    spells = possession_spells(touches)
    assert [s["team"] for s in spells] == [0, 1, 0]
    assert spells[0]["touches"] == [0, 1]
    assert spells[0]["f_start"] == 0 and spells[0]["f_end"] == 30


def _pass(frame, player, recipient):
    return Event(index=0, period=1, frame=frame, time_sec=frame / 25, type="Pass",
                 team=0, player=player, location=(0, 0),
                 details={"recipient": recipient})


GOLDEN = [{"segments": [{
    "name": "seg", "f_start": 0, "f_end": 1000,
    "passes": [
        {"kick": 200, "from": 7, "to": 9, "outcome": "complete"},
        {"kick": 500, "from": 9, "to": 10, "outcome": "complete"},
    ],
}]}]


def test_score_passes_counts_true_positives_misses_and_false_alarms():
    events = [
        _pass(210, 7, 9),    # matches the first golden pass (within tolerance)
        _pass(520, 9, 11),   # right passer, wrong recipient: not a match
        _pass(800, 4, 5),    # no golden pass here: false positive
    ]
    res = score_passes(events, GOLDEN)
    assert res["n_golden"] == 2
    assert len(res["tp"]) == 1
    assert len(res["fn"]) == 1
    assert len(res["fp"]) == 2


def test_score_passes_ignores_system_passes_near_segment_edges():
    res = score_passes([_pass(980, 4, 5)], GOLDEN)
    assert res["fp"] == []
