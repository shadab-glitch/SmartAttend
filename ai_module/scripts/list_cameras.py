"""Probe camera indices and URLs to find the DroidCam device.

Run from the repo root (with DroidCam Client already connected):
    python -m ai_module.scripts.list_cameras
    python -m ai_module.scripts.list_cameras --url http://192.168.1.5:4747/video
"""
import argparse

import cv2

from ai_module import config


def probe_capture(label: str, cap: cv2.VideoCapture) -> bool:
    if not cap.isOpened():
        print(f"[ -- ] {label}: cannot open")
        return False

    frame = None
    for _ in range(10):  # warm-up reads
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            break
    else:
        print(f"[ !! ] {label}: opened but no frames")
        return False

    h, w = frame.shape[:2]
    brightness = float(frame.mean())
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in label)
    out = config.TMP_DIR / f"probe_{safe}.jpg"
    cv2.imwrite(str(out), frame)
    note = "  (very dark - probably not a live camera)" if brightness < 5 else ""
    print(f"[ OK ] {label}: {w}x{h}, mean brightness {brightness:.1f}{note}")
    print(f"       snapshot saved -> {out}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-index", type=int, default=9)
    parser.add_argument("--url", type=str, default=None,
                        help="Also test a direct stream URL")
    args = parser.parse_args()

    found = []
    print("Probing camera indices with DirectShow...\n")
    for i in range(args.max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if probe_capture(f"index {i}", cap):
            found.append(i)
        cap.release()

    if args.url:
        print("\nProbing URL...\n")
        cap = cv2.VideoCapture(args.url)
        probe_capture(args.url, cap)
        cap.release()

    print("\nUsable indices:", found if found else "none")
    print("Open the saved snapshots to see which index is your phone,")
    print("then set CAMERA_INDEX in ai_module/config.py.")


if __name__ == "__main__":
    main()