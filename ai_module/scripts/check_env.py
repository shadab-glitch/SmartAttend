"""Environment sanity check for the SmartAttend AI module.

Run from the repo root:
    python -m ai_module.scripts.check_env
    python -m ai_module.scripts.check_env --load-model   (downloads buffalo_l ~300MB on first run)
"""
import argparse
import platform
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-model", action="store_true",
                        help="Also initialise InsightFace buffalo_l")
    args = parser.parse_args()

    print(f"Python      : {sys.version.split()[0]} ({platform.architecture()[0]})")
    print(f"Platform    : {platform.platform()}")

    ok = True
    for name in ("numpy", "cv2", "onnxruntime", "insightface"):
        try:
            module = __import__(name)
            print(f"{name:<12}: OK  (version {getattr(module, '__version__', '?')})")
        except Exception as exc:  # noqa: BLE001 - we want to report any import failure
            ok = False
            print(f"{name:<12}: FAILED -> {exc}")

    try:
        import onnxruntime as ort
        print(f"ORT provider: {ort.get_available_providers()}")
    except Exception:
        pass

    if args.load_model and ok:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        print("InsightFace : buffalo_l loaded successfully")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())