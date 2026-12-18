"""Simple IoU face tracker with per-track identity voting."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from ai_module import config


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    missed: int = 0
    age: int = 1
    history: Deque[Tuple[str, Optional[str], float]] = field(
        default_factory=lambda: deque(maxlen=config.STABLE_WINDOW))
    stable_id: Optional[str] = None
    stable_score: float = 0.0

    def add_observation(self, status: str, student_id: Optional[str], score: float) -> None:
        """status: 'recognized' | 'unknown' | 'ambiguous'."""
        self.history.append((status, student_id, score))
        self._update_stable()

    def _update_stable(self) -> None:
        self.stable_id, self.stable_score = None, 0.0
        n = len(self.history)
        votes = Counter(sid for st, sid, _ in self.history if st == "recognized")
        if not votes:
            return
        sid, count = votes.most_common(1)[0]
        if count >= config.STABLE_MIN_VOTES and count / n >= config.STABLE_MIN_FRACTION:
            scores = [s for st, i, s in self.history if st == "recognized" and i == sid]
            self.stable_id, self.stable_score = sid, float(np.mean(scores))

    def votes_for_best(self) -> Tuple[Optional[str], int]:
        votes = Counter(sid for st, sid, _ in self.history if st == "recognized")
        return votes.most_common(1)[0] if votes else (None, 0)


class FaceTracker:
    def __init__(self, iou_min: float = config.TRACK_IOU_MIN,
                 max_missed: int = config.TRACK_MAX_MISSED):
        self.iou_min = iou_min
        self.max_missed = max_missed
        self.tracks: List[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = []

    def update(self, bboxes: List[np.ndarray]) -> List[Track]:
        """Match detections to tracks. Returns one Track per bbox, in the same order."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, b in enumerate(bboxes):
                v = iou(t.bbox, b)
                if v >= self.iou_min:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)           # best overlaps first

        used_t, used_d = set(), set()
        assigned: List[Optional[Track]] = [None] * len(bboxes)
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self.tracks[ti]
            t.bbox, t.missed, t.age = bboxes[di], 0, t.age + 1
            assigned[di] = t

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1

        for di, b in enumerate(bboxes):
            if assigned[di] is None:
                t = Track(self._next_id, b)
                self._next_id += 1
                self.tracks.append(t)
                assigned[di] = t

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return assigned  # type: ignore[return-value]