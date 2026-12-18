import numpy as np

from ai_module.face_tracking import FaceTracker, Track


def test_same_face_keeps_id():
    t = FaceTracker()
    a = t.update([np.array([100, 100, 200, 200])])[0].track_id
    b = t.update([np.array([105, 102, 205, 202])])[0].track_id
    assert a == b


def test_track_dies_after_max_missed():
    t = FaceTracker(max_missed=2)
    t.update([np.array([0, 0, 50, 50])])
    for _ in range(3):
        t.update([])
    assert t.tracks == []


def test_confirmation_needs_votes():
    tr = Track(1, np.array([0, 0, 10, 10]))
    for _ in range(4):
        tr.add_observation("recognized", "ST101", 0.7)
    assert tr.stable_id is None            # only 4 votes
    tr.add_observation("recognized", "ST101", 0.7)
    assert tr.stable_id == "ST101"


def test_unknown_frames_prevent_confirmation():
    tr = Track(1, np.array([0, 0, 10, 10]))
    for i in range(10):
        tr.add_observation("recognized" if i % 2 == 0 else "unknown", "ST101", 0.6)
    assert tr.stable_id is None            # only 50% of the window