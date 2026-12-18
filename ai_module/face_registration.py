"""Student registration: collect good face samples and build a representative embedding."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ai_module import config, embedding_manager
from ai_module.face_quality import assess_quality

logger = logging.getLogger(__name__)


@dataclass
class RegistrationStatus:
    collected: int
    target: int
    message: str
    done: bool = False


class RegistrationSession:
    """Feeds on frames one at a time. Call process(frame, faces) for each frame."""

    def __init__(self, student_id: str,
                 target: int = config.REG_NUM_SAMPLES,
                 min_gap_sec: float = config.REG_MIN_SECONDS_BETWEEN):
        self.student_id = student_id
        self.target = target
        self.min_gap_sec = min_gap_sec
        self._samples: List[np.ndarray] = []
        self._last_capture = 0.0

    def process(self, frame: np.ndarray, faces: list) -> RegistrationStatus:
        if len(self._samples) >= self.target:
            return RegistrationStatus(len(self._samples), self.target, "Enough samples", True)

        if len(faces) == 0:
            return self._status("No face visible")
        if len(faces) > 1:
            return self._status("Only ONE person in view during registration")

        face = faces[0]
        q = assess_quality(frame, face)
        if not q.passed:
            return self._status("Rejected: " + ", ".join(q.reasons))
        if face.embedding is None:
            raise RuntimeError("Detector must be created with with_embeddings=True")

        now = time.time()
        if now - self._last_capture < self.min_gap_sec:
            return self._status("Hold on... slightly change your head angle")

        self._samples.append(face.embedding)
        self._last_capture = now
        done = len(self._samples) >= self.target
        return RegistrationStatus(len(self._samples), self.target,
                                  "Captured!" if not done else "Enough samples", done)

    def _status(self, message: str) -> RegistrationStatus:
        return RegistrationStatus(len(self._samples), self.target, message)

    def finish(self) -> Optional[np.ndarray]:
        """Filter inconsistent samples and return the kept samples (N,512), or None if failed."""
        if len(self._samples) < config.REG_MIN_SAMPLES_KEPT:
            logger.warning("Too few samples: %d", len(self._samples))
            return None

        arr = np.stack(self._samples)
        mean = arr.mean(axis=0)
        mean /= (np.linalg.norm(mean) + 1e-12)
        sims = arr @ mean                       # cosine similarity of each sample to the mean
        keep = sims >= config.REG_MIN_CONSISTENCY
        logger.info("Sample similarities to mean: min %.2f, max %.2f, kept %d/%d",
                    sims.min(), sims.max(), int(keep.sum()), len(arr))

        if keep.sum() < config.REG_MIN_SAMPLES_KEPT:
            logger.warning("Too few consistent samples (%d)", int(keep.sum()))
            return None
        return arr[keep]

    def save(self) -> bool:
        kept = self.finish()
        if kept is None:
            return False
        embedding_manager.save_student(self.student_id, kept)
        return True