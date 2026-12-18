"""Live face detection on the camera feed.

Run from the repo root (with (venv) active):
    python -m ai_module.scripts.detect_live

Keys: q = quit, s = save snapshot to ai_module/data/tmp/
"""
import logging
import time

import cv2

from ai_module import config
from ai_module.camera import Camera, CameraError
from ai_module.face_detection import FaceDetector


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

            t0 = time.perf_counter()
            faces = detector.detect(frame)
            ms = (time.perf_counter() - t0) * 1000

            for face in faces:
                x1, y1, x2, y2 = face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{face.score:.2f}  {face.width}x{face.height}px",
                            (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                for (px, py) in face.landmarks.astype(int):
                    cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)

            cv2.putText(frame, f"Faces: {len(faces)}   detect: {ms:.0f} ms",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.imshow("SmartAttend - Face Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                path = config.TMP_DIR / f"detect_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())