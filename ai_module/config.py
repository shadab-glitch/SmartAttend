"""Central configuration for the SmartAttend AI module.

Values here are the single source of truth. Later milestones will add
detection, recognition, and API settings to this file.
"""
from pathlib import Path

# ---- Paths ----
AI_MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = AI_MODULE_DIR / "data"
TMP_DIR = DATA_DIR / "tmp"

# ---- Camera ----
# Set CAMERA_URL to use a direct stream (e.g. "http://192.168.1.5:4747/video").
# If CAMERA_URL is None, CAMERA_INDEX is used instead.
# Find the right index with: python -m ai_module.scripts.list_cameras
CAMERA_INDEX = 1
CAMERA_URL = "http://192.168.0.100:4747/video"

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_MAX_RECONNECT_ATTEMPTS = 5
CAMERA_RECONNECT_DELAY_SEC = 2.0


def get_camera_source():
    """Return the configured camera source (URL string or integer index)."""
    return CAMERA_URL if CAMERA_URL else CAMERA_INDEX

# ---- Face detection ----
DET_SIZE = (640, 640)   # model input size; smaller = faster, but misses small faces
DET_THRESH = 0.5        # minimum detector confidence to keep a face

# ---- Face quality gate (starting values: tune using quality_live) ----
QUALITY_MIN_FACE_PX = 80         # minimum face width in pixels
QUALITY_MIN_DET_SCORE = 0.60     # minimum detector confidence
QUALITY_MIN_BLUR = 60.0          # Laplacian variance; below = too blurry
QUALITY_MIN_BRIGHTNESS = 60      # mean gray level; below = too dark
QUALITY_MAX_BRIGHTNESS = 200     # above = washed out
QUALITY_MAX_YAW = 0.35           # head turn ratio; higher = more turned
QUALITY_MAX_ROLL_DEG = 25.0      # head tilt in degrees
QUALITY_EDGE_MARGIN_PX = 5       # face must be this far from frame edges

# ---- Registration ----
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
REG_NUM_SAMPLES = 10              # good samples to collect per student
REG_MIN_SECONDS_BETWEEN = 0.6     # gap between samples, so they differ slightly
REG_MIN_CONSISTENCY = 0.40        # a sample must match the sample mean at least this much
REG_MIN_SAMPLES_KEPT = 6          # fewer than this after filtering = registration fails

# ---- Recognition (PROVISIONAL: must be calibrated with real genuine/impostor data) ----
RECOG_THRESHOLD = 0.45        # minimum cosine similarity to accept a match
RECOG_MIN_MARGIN = 0.05       # best must beat second-best by at least this much

# ---- Tracking and stability (starting values: tune with stable_live) ----
TRACK_IOU_MIN = 0.3        # min box overlap to treat as the same face
TRACK_MAX_MISSED = 15      # frames a track survives without a detection
STABLE_WINDOW = 10         # recent recognition results remembered per track
STABLE_MIN_VOTES = 5       # same student needed at least this many times
STABLE_MIN_FRACTION = 0.6  # and at least this share of the window