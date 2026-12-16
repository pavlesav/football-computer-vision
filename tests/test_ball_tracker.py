"""Pitch-space Kalman ball tracker: projection, filtering and hindsight bridging."""
import numpy as np
import pandas as pd

from src.ball_tracker import (BallKalman, BallTrackerParams, _bridge_gaps,
                              project_point_to_pitch)

PITCH_L, PITCH_W = 105.0, 68.0


def _identity_camera():
    # PnLCalib convention: pitch origin at the centre spot, z=0 is the ground.
    # With P[:, [0, 1, 3]] = I, image coordinates equal centred pitch metres.
    P = np.zeros((3, 4))
    P[0, 0] = P[1, 1] = P[2, 3] = 1.0
    return P


def test_projection_maps_centre_spot_to_pitch_centre():
    assert project_point_to_pitch(0.0, 0.0, _identity_camera()) == (52.5, 34.0)


def test_projection_rejects_points_far_off_the_pitch():
    assert project_point_to_pitch(500.0, 0.0, _identity_camera()) is None


def test_kalman_follows_a_constant_velocity_ball():
    kf = BallKalman(BallTrackerParams())
    fps, v = 25.0, 10.0  # 10 m/s along the x axis
    rows = [kf.step(f, [(20.0 + v * f / fps, 30.0, 0.9)]) for f in range(50)]
    last = rows[-1]
    assert last["source"] == "detected"
    assert abs(last["vx"] - v) < 1.0
    assert abs(last["vy"]) < 0.5


def test_kalman_coasts_through_a_short_detection_gap():
    kf = BallKalman(BallTrackerParams())
    fps, v = 25.0, 10.0
    for f in range(30):
        kf.step(f, [(20.0 + v * f / fps, 30.0, 0.9)])
    gap = [kf.step(f, []) for f in range(30, 40)]
    assert all(r["source"] == "kalman" for r in gap)
    # Ten frames at ~10 m/s is ~4 m; the coasted estimate should be close.
    expected_x = 20.0 + v * 39 / fps
    assert abs(gap[-1]["x"] - expected_x) < 1.0


def test_kalman_rejects_a_teleporting_false_detection():
    kf = BallKalman(BallTrackerParams())
    for f in range(20):
        kf.step(f, [(50.0, 30.0, 0.9)])
    row = kf.step(20, [(10.0, 60.0, 0.5)])  # 50 m away in one frame
    assert row["source"] == "kalman"
    assert abs(row["x"] - 50.0) < 1.0


def _track_frame(xs, sources):
    n = len(xs)
    return pd.DataFrame({"x": xs, "y": np.full(n, 34.0), "vx": np.zeros(n),
                         "vy": np.zeros(n), "source": sources})


def test_bridge_fills_a_gap_between_two_detections_linearly():
    xs = np.array([10.0, 99.0, 99.0, 99.0, 14.0])
    df = _track_frame(xs, ["detected", "kalman", "kalman", "kalman", "detected"])
    out = _bridge_gaps(df, np.ones(5, dtype=bool), max_gap=60, fps=25.0)
    assert list(out["source"]) == ["detected", "bridged", "bridged", "bridged", "detected"]
    np.testing.assert_allclose(out["x"], [10.0, 11.0, 12.0, 13.0, 14.0])
    np.testing.assert_allclose(out["vx"].iloc[1:4], 25.0)


def test_bridge_refuses_physically_impossible_speeds():
    xs = np.array([0.0, 0.0, 0.0, 100.0])  # 100 m in 3 frames is 833 m/s
    df = _track_frame(xs, ["detected", "kalman", "kalman", "detected"])
    out = _bridge_gaps(df, np.ones(4, dtype=bool), max_gap=60, fps=25.0)
    assert "bridged" not in set(out["source"])


def test_bridge_never_crosses_non_gameplay_frames():
    xs = np.array([10.0, 0.0, 0.0, 13.0])
    df = _track_frame(xs, ["detected", "kalman", "kalman", "detected"])
    gameplay = np.array([True, True, False, True])  # a replay cut inside the gap
    out = _bridge_gaps(df, gameplay, max_gap=60, fps=25.0)
    assert "bridged" not in set(out["source"])
