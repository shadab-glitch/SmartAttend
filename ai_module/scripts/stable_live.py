"""Live stable recognition with tracking and one-event-per-student.

Run from the repo root (with (venv) active):
    python -m ai_module.scripts.stable_live

Green = confirmed, Yellow = collecting votes, Orange = ambiguous,
Red = unknown, Magenta = conflict, Gray = low quality.
Keys: q = quit, r = reset session (allows events to fire again)
"""
import logging
import time

import cv2

from ai_module import config, embedding_manager
from ai_module.attendance_recognition import AttendancePipeline
from ai_module.camera import Camera, CameraError
from ai_module.face_detection import FaceDetector
from ai_module.face_recognition import FaceRecognizer

COLORS = {
    "confirmed": (0, 255, 0),
    "recognizing": (0, 255, 255),
    "ambiguous": (0, 165, 255),
    "unknown": (0, 0, 255),
    "conflict": (255, 0, 255),
    "low_quality": (160, 160, 160),
}


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    gallery = embedding_manager.load_all()
    if not gallery:
        print("No registered students. Run register_student first.")
        return 1
    print("Registered:", list(gallery.keys()))

    print("Loading models...")
    pipeline = AttendancePipeline(FaceDetector(with_embeddings=True), FaceRecognizer(gallery))

    camera = Camera(
        config.get_camera_source(),
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
        max_reconnect_attempts=config.CAMERA_MAX_RECONNECT_ATTEMPTS,
        reconnect_delay=config.CAMERA_RECONNECT_DELAY_SEC,
    )
    try:
        camera.open()
    except CameraError as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        while True:
            try:
                _, frame = camera.read()
            except CameraError as exc:
                print(f"Camera lost: {exc}")
                return 1

            t0 = time.perf_counter()
            views, events = pipeline.process(frame)
            ms = (time.perf_counter() - t0) * 1000

            for ev in events:
                print("EVENT:", ev)

            for v in views:
                x1, y1, x2, y2 = v.face.bbox
                color = COLORS[v.state]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                if v.state == "confirmed":
                    label = f"#{v.track.track_id} {v.track.stable_id}"
                elif v.state == "recognizing":
                    sid, n = v.track.votes_for_best()
                    label = f"#{v.track.track_id} {sid}? {n}/{config.STABLE_MIN_VOTES} votes"
                elif v.state == "low_quality":
                    label = f"#{v.track.track_id} " + ", ".join(v.quality.reasons)
                else:
                    label = f"#{v.track.track_id} {v.state}"
                cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if v.match is not None:
                    cv2.putText(frame, f"score {v.match.best_score:.2f}",
                                (x1, min(y2 + 20, frame.shape[0] - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.putText(frame,
                        f"Faces {len(views)}  tracks {len(pipeline.tracker.tracks)}  "
                        f"{ms:.0f} ms  events {len(pipeline.emitted)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "Present: " + ", ".join(sorted(pipeline.emitted)),
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("SmartAttend - Stable Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                pipeline.reset_session()
                print("Session reset.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())