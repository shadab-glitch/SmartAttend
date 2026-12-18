"""Face detection and embedding using InsightFace (buffalo_l: SCRFD + ArcFace)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from insightface.app import FaceAnalysis

from ai_module import config

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    bbox: np.ndarray        # [x1, y1, x2, y2] in pixels (ints)
    score: float            # detector confidence (NOT a recognition probability)
    landmarks: np.ndarray   # 5 points: left eye, right eye, nose, left mouth, right mouth
    embedding: Optional[np.ndarray] = None   # 512-d, L2-normalized (only if enabled)

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return int(self.bbox[3] - self.bbox[1])


class FaceDetector:
    def __init__(self, det_size=config.DET_SIZE, det_thresh=config.DET_THRESH,
                 with_embeddings: bool = False):
        modules = ["detection", "recognition"] if with_embeddings else ["detection"]
        self.with_embeddings = with_embeddings
        self._app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=modules,
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=det_size, det_thresh=det_thresh)
        logger.info("FaceDetector ready (det_size=%s, thresh=%.2f, embeddings=%s)",
                    det_size, det_thresh, with_embeddings)

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedFace]:
        """Detect all faces in a BGR frame (the format OpenCV gives you)."""
        faces = self._app.get(frame_bgr)
        results = []
        for f in faces:
            emb = None
            if self.with_embeddings:
                emb = np.asarray(f.normed_embedding, dtype=np.float32)
            results.append(
                DetectedFace(
                    bbox=f.bbox.astype(int),
                    score=float(f.det_score),
                    landmarks=f.kps,
                    embedding=emb,
                )
            )
        return results