"""Live recognition (single-frame; stability tracking comes in Milestone 6).

Run from the repo root (with (venv) active):
    python -m ai_module.scripts.recognize_live

Green = recognized, Orange = ambiguous, Red = unknown, Gray = low quality (not recognized).
Keys: q = quit
"""
import logging
import time

import cv2

from ai_module import config, embedding_manager
from ai_module.camera import Camera, CameraError
from ai_module.face_detection import FaceDetector
from ai_module.face_quality import assess_quality
from ai_module.face_recognition import FaceRecognizer


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    gallery = embedding_manager.load_all()
    if not gallery:
        print("No registered students. Run register_student first.")
        return 1
    print("Registered:", list(gallery.keys()))

    print("Loading models...")
    detector = FaceDetector(with_embeddings=True)
    recognizer = FaceRecognizer(gallery)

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
            faces = detector.detect(frame)
            ms = (time.perf_counter() - t0) * 1000

            for face in faces:
                x1, y1, x2, y2 = face.bbox
                q = assess_quality(frame, face)

                if not q.passed:
                    color = (160, 160, 160)
                    label = "low quality: " + ", ".join(q.reasons)
                    detail = ""
                else:
                    r = recognizer.match(face.embedding)
                    detail = f"best {r.best_id} {r.best_score:.2f} | 2nd {r.second_score:.2f}"
                    if r.status == "recognized":
                        color, label = (0, 255, 0), r.student_id
                    elif r.status == "ambiguous":
                        color, label = (0, 165, 255), "ambiguous"
                    else:
                        color, label = (0, 0, 255), "unknown"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if detail:
                    cv2.putText(frame, detail, (x1, min(y2 + 20, frame.shape[0] - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.putText(frame, f"Faces: {len(faces)}   pipeline: {ms:.0f} ms   thr {config.RECOG_THRESHOLD}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("SmartAttend - Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())