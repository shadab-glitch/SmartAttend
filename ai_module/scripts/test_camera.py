"""Live camera preview using the Camera class.

Run from the repo root:
    python -m ai_module.scripts.test_camera
    python -m ai_module.scripts.test_camera --index 1
    python -m ai_module.scripts.test_camera --url http://192.168.1.5:4747/video

Keys: q = quit, s = save snapshot to ai_module/data/tmp/
"""
import argparse
import logging
import time

import cv2

from ai_module import config
from ai_module.camera import Camera, CameraError


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--url", type=str, default=None)
    args = parser.parse_args()

    if args.url:
        source = args.url
    elif args.index is not None:
        source = args.index
    else:
        source = config.get_camera_source()

    camera = Camera(
        source,
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
        max_reconnect_attempts=config.CAMERA_MAX_RECONNECT_ATTEMPTS,
        reconnect_delay=config.CAMERA_RECONNECT_DELAY_SEC,
    )

    try:
        camera.open()
    except CameraError as exc:
        print(f"ERROR: {exc}")
        print("Checklist: is DroidCam Client connected? Is another app using the camera?")
        print("Run: python -m ai_module.scripts.list_cameras")
        return 1

    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    frame_count = 0
    fps = 0.0
    window_start = time.time()

    try:
        while True:
            try:
                _, frame = camera.read()
            except CameraError as exc:
                print(f"Camera lost: {exc}")
                return 1

            frame_count += 1
            elapsed = time.time() - window_start
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                window_start = time.time()

            h, w = frame.shape[:2]
            cv2.putText(frame, f"{w}x{h}  {fps:.1f} FPS  (q=quit, s=snapshot)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("SmartAttend - Camera Test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                path = config.TMP_DIR / f"snapshot_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())