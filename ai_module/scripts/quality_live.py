"""Live face detection + quality gate.

Run from the repo root (with (venv) active):
    python -m ai_module.scripts.quality_live

Green box = passes the gate. Red box = rejected, with the reasons.
Keys: q = quit, s = save snapshot to ai_module/data/tmp/
"""
import logging
import time

import cv2

from ai_module import config
from ai_module.camera import Camera, CameraError
from ai_module.face_detection import FaceDetector
from ai_module.face_quality import assess_quality


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    print("Loading face detector...")
    detector = FaceDetector()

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

    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            try:
                _, frame = camera.read()
            except CameraError as exc:
                print(f"Camera lost: {exc}")
                return 1

            faces = detector.detect(frame)
            passed_count = 0

            for face in faces:
                q = assess_quality(frame, face)
                passed_count += int(q.passed)
                color = (0, 255, 0) if q.passed else (0, 0, 255)
                x1, y1, x2, y2 = face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = "OK" if q.passed else ", ".join(q.reasons)
                cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                m = q.metrics
                line1 = f"size {m['size']:.0f}  score {m['score']:.2f}"
                line2 = f"blur {m['blur']:.0f}  bright {m['brightness']:.0f}"
                line3 = f"yaw {m['yaw']:.2f}  roll {m['roll']:.0f}"
                for i, text in enumerate((line1, line2, line3)):
                    cv2.putText(frame, text, (x1, min(y2 + 18 + i * 18, frame.shape[0] - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.putText(frame, f"Faces: {len(faces)}   usable: {passed_count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.imshow("SmartAttend - Quality Gate", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                path = config.TMP_DIR / f"quality_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())