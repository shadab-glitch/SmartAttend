"""Main AI pipeline: detect -> quality -> recognize -> track -> stable events."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from ai_module.face_detection import DetectedFace, FaceDetector
from ai_module.face_quality import QualityResult, assess_quality
from ai_module.face_recognition import FaceRecognizer, MatchResult
from ai_module.face_tracking import FaceTracker, Track


@dataclass
class FaceView:
    face: DetectedFace
    track: Track
    quality: QualityResult
    match: Optional[MatchResult]
    state: str   # low_quality | unknown | ambiguous | recognizing | confirmed | conflict


class AttendancePipeline:
    def __init__(self, detector: FaceDetector, recognizer: FaceRecognizer,
                 tracker: Optional[FaceTracker] = None):
        self.detector = detector
        self.recognizer = recognizer
        self.tracker = tracker or FaceTracker()
        self.emitted: Dict[str, str] = {}      # student_id -> timestamp of first event

    def reset_session(self) -> None:
        """Start a new attendance session: forget emitted events and tracks."""
        self.emitted.clear()
        self.tracker.reset()

    def process(self, frame) -> Tuple[List[FaceView], List[dict]]:
        faces = self.detector.detect(frame)
        tracks = self.tracker.update([f.bbox for f in faces])

        views: List[FaceView] = []
        for face, track in zip(faces, tracks):
            q = assess_quality(frame, face)
            match = None
            if q.passed:
                match = self.recognizer.match(face.embedding)
                track.add_observation(match.status, match.student_id, match.best_score)
            views.append(FaceView(face, track, q, match, "low_quality"))

        # Conflict rule: one student can't be two faces in the same frame.
        by_student: Dict[str, List[FaceView]] = {}
        for v in views:
            if v.track.stable_id:
                by_student.setdefault(v.track.stable_id, []).append(v)
        conflicted = set()
        for group in by_student.values():
            if len(group) > 1:
                group.sort(key=lambda v: v.track.stable_score, reverse=True)
                conflicted.update(id(v) for v in group[1:])

        events: List[dict] = []
        for v in views:
            sid = v.track.stable_id
            if id(v) in conflicted:
                v.state = "conflict"
            elif sid:
                v.state = "confirmed"
                if sid not in self.emitted:
                    ts = datetime.now().isoformat(timespec="seconds")
                    self.emitted[sid] = ts
                    events.append({
                        "student_id": sid,
                        "similarity": round(v.track.stable_score, 4),
                        "status": "recognized",
                        "source": "face_recognition",
                        "timestamp": ts,
                    })
            elif v.match is None:
                v.state = "low_quality"
            elif v.match.status == "recognized":
                v.state = "recognizing"     # right so far, still collecting votes
            else:
                v.state = v.match.status    # unknown | ambiguous
        return views, events