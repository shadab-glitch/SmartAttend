"""Register a student from the live camera.

Run from the repo root (with (venv) active):
    python -m ai_module.scripts.register_student --id ST101

Only register people who have given informed consent.
Keys: q = cancel
"""
import argparse
import logging

import cv2

from ai_module import config, embedding_manager
from ai_module.camera import Camera, CameraError
from ai_module.face_detection import FaceDetector
from ai_module.face_registration import RegistrationSession


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="Student ID, e.g. ST101")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing registration")
    args = parser.parse_args()

    try:
        if embedding_manager.student_exists(args.id) and not args.overwrite:
            print(f"{args.id} is already registered. Use --overwrite to replace it.")
            return 1
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    answer = input(f"Has {args.id} given informed consent to store their face data? (yes/no): ")
    if answer.strip().lower() != "yes":
        print("Registration cancelled: consent not confirmed.")
        return 1

    print("Loading models...")
    detector = FaceDetector(with_embeddings=True)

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

    session = RegistrationSession(args.id)
    finished = False
    try:
        while True:
            try:
                _, frame = camera.read()
            except CameraError as exc:
                print(f"Camera lost: {exc}")
                return 1

            faces = detector.detect(frame)
            status = session.process(frame, faces)

            for face in faces:
                x1, y1, x2, y2 = face.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(frame, f"Registering {args.id}: {status.collected}/{status.target}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(frame, status.message, (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("SmartAttend - Registration", frame)

            if status.done:
                finished = True
                break
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Cancelled.")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if not finished:
        return 1

    if session.save():
        print(f"SUCCESS: {args.id} registered.")
        print("Registered students:", embedding_manager.list_students())
        return 0
    print("FAILED: not enough consistent samples. Try again in steady, even light.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())