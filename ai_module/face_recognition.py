"""Matching a face embedding against registered students."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ai_module import config


@dataclass
class MatchResult:
    status: str                    # "recognized" | "unknown" | "ambiguous" | "no_gallery"
    student_id: Optional[str]      # set only when status == "recognized"
    best_id: Optional[str]         # closest student, even if rejected (for debugging)
    best_score: float
    second_score: float


class FaceRecognizer:
    def __init__(self, gallery: Dict[str, np.ndarray],
                 threshold: float = config.RECOG_THRESHOLD,
                 min_margin: float = config.RECOG_MIN_MARGIN):
        self.threshold = threshold
        self.min_margin = min_margin
        self.ids = list(gallery.keys())
        # Matrix (num_students, 512): one dot product compares against everyone at once.
        self.matrix = (np.stack([gallery[i] for i in self.ids]).astype(np.float32)
                       if self.ids else np.zeros((0, 512), dtype=np.float32))

    def match(self, embedding: np.ndarray) -> MatchResult:
        if len(self.ids) == 0:
            return MatchResult("no_gallery", None, None, 0.0, 0.0)

        scores = self.matrix @ embedding            # cosine similarity per student
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        best_score = float(scores[best])
        second_score = float(scores[order[1]]) if len(order) > 1 else -1.0

        if best_score < self.threshold:
            return MatchResult("unknown", None, self.ids[best], best_score, second_score)
        if len(order) > 1 and (best_score - second_score) < self.min_margin:
            return MatchResult("ambiguous", None, self.ids[best], best_score, second_score)
        return MatchResult("recognized", self.ids[best], self.ids[best], best_score, second_score)