# SmartAttend: AI/ML Layer

The computer-vision and face-recognition module of **SmartAttend**, an AI-based attendance and classroom analytics system. This module reads a live camera feed, detects faces, checks their quality, recognizes registered students, keeps identities stable across frames, and produces one structured **recognition event** per student per session.

> **Scope of this README:** the AI/ML layer only. The Flask backend, database and frontend are developed by other team members. Sending events to the backend is **not covered here**; the module only *produces* events (printed in the terminal) in the format the backend will consume.

---

## 1. What this module does

```
Phone camera (DroidCam) -> OpenCV -> Face detection -> Quality gate -> Embedding (ArcFace)
        -> Matching (cosine similarity) -> Tracking + voting -> One event per student
```

| Stage | What happens | File |
|---|---|---|
| Camera input | Opens the phone camera, reads frames, reconnects on failure | `camera.py` |
| Face detection | Finds every face, with box, confidence and 5 landmarks | `face_detection.py` |
| Quality gate | Rejects small, blurry, dark, cut-off or turned faces | `face_quality.py` |
| Registration | Captures samples and stores a student's embedding | `face_registration.py`, `embedding_manager.py` |
| Recognition | Compares a face to registered students, rejects unknowns | `face_recognition.py` |
| Stability | Tracks faces across frames and confirms by voting | `face_tracking.py`, `attendance_recognition.py` |

The AI module **never decides final attendance**. It only reports "this student was seen, with this score". The backend decides what counts as attendance.

---

## 2. Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.11 (3.10 also works) |
| Video and image handling | OpenCV (`opencv-python`) |
| Face detection | InsightFace, SCRFD detector (from the `buffalo_l` model pack) |
| Face recognition | InsightFace, ArcFace ResNet-50 (`w600k_r50`), 512-dimensional embeddings |
| Model execution | ONNX Runtime (CPU) |
| Similarity | Cosine similarity (dot product of L2-normalized embeddings) |
| Numerics | NumPy |
| Camera | Android phone via DroidCam |

**Licensing note:** the InsightFace code is MIT-licensed, but the pretrained `buffalo_l` models are provided for **non-commercial research use only**. This is fine for an academic project. A commercial deployment would need a differently licensed model.

---

## 3. Project structure

```
SmartAttend/
├── ai_module/
│   ├── __init__.py
│   ├── config.py                  # all settings in one place
│   ├── camera.py                  # camera wrapper with reconnect
│   ├── face_detection.py          # detector + embedding extractor
│   ├── face_quality.py            # quality gate
│   ├── embedding_manager.py       # save / load / delete stored embeddings
│   ├── face_registration.py       # collects samples for one student
│   ├── face_recognition.py        # matches an embedding against the gallery
│   ├── face_tracking.py           # IoU tracker + identity voting
│   ├── attendance_recognition.py  # the full pipeline, emits events
│   ├── scripts/                   # runnable programs
│   │   ├── check_env.py
│   │   ├── list_cameras.py
│   │   ├── test_camera.py
│   │   ├── detect_live.py
│   │   ├── quality_live.py
│   │   ├── register_student.py
│   │   ├── list_students.py
│   │   ├── recognize_live.py
│   │   └── stable_live.py
│   ├── tests/
│   │   └── test_tracking.py
│   ├── evaluation/                # (planned) calibration and metrics scripts
│   ├── models/                    # (git-ignored)
│   └── data/                      # (git-ignored) ALL biometric data
│       ├── embeddings/            # registered students (.npz)
│       ├── registered_faces/      # unused: no face photos are stored
│       └── tmp/                   # snapshots and debug images
├── backend/                       # other team member
├── frontend/                      # other team member
├── database/
├── requirements.txt
├── .gitignore
└── README.md
```

**Rule of thumb:**
- `ai_module/*.py` are **reusable modules** (imported by other code).
- `ai_module/scripts/*.py` are **runnable programs** (started from the terminal). They import the modules.

---

## 4. Setup and installation (Windows)

### 4.1 Prerequisites
1. **Python 3.11 (64-bit)** from python.org. Tick **"Add python.exe to PATH"** during install.
2. **VS Code** (optional but recommended) with the Microsoft Python extension.
3. **DroidCam** app on the Android phone (and, optionally, DroidCam Client on the laptop).

### 4.2 Create the project and virtual environment
Run in PowerShell:

```powershell
cd C:\Projects\SmartAttend
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is blocked, run this once and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt must start with `(venv)`. **Re-run the activate line in every new terminal.**

### 4.3 Install dependencies
`requirements.txt` for the AI layer:

```text
numpy>=1.24,<2
opencv-python>=4.8,<4.12
onnxruntime>=1.16
insightface>=0.7.3
pytest>=7.4
```

```powershell
pip install "numpy<2" "opencv-python>=4.8,<4.12" onnxruntime
pip install insightface
pip install pytest
```

Notes:
- Use **CPU** `onnxruntime` only. Do not install `onnxruntime-gpu` alongside it.
- Use `opencv-python`, not `opencv-python-headless`, because the scripts open video windows.
- If `insightface` fails with *"Microsoft Visual C++ 14.0 or greater is required"*, install the Microsoft C++ Build Tools ("Desktop development with C++") and retry.
- The `buffalo_l` model (about 300 MB) downloads automatically on first use into `C:\Users\<you>\.insightface\models\`, outside the repository.

### 4.4 Connect the phone camera
1. Phone and laptop on the **same Wi-Fi**.
2. Open the DroidCam app on the phone and keep the screen on. Note the **IP address** it shows (port `4747`).
3. In a browser on the laptop, open `http://PHONE_IP:4747/video`. You should see live video. **Close the tab afterwards.**
4. Close DroidCam Client on the laptop. Only **one** client can use the stream at a time; a second one gets "DroidCam is Busy or Unavailable".
5. Put the URL in `ai_module/config.py`:

```python
CAMERA_URL = "http://PHONE_IP:4747/video"
```

The phone's IP can change when the router reassigns addresses. If the camera stops opening, re-check the IP shown in the app first.

---

## 5. Running the full AI layer (commands in order)

Run everything from the repository root (`SmartAttend/`) with `(venv)` active, using `python -m ...` so imports work.

| Step | Purpose | Command |
|---|---|---|
| 1 | Check that libraries work | `python -m ai_module.scripts.check_env` |
| 1b | Also load the model (downloads on first run) | `python -m ai_module.scripts.check_env --load-model` |
| 2 | Find camera indices (only needed for index-based cameras) | `python -m ai_module.scripts.list_cameras` |
| 3 | Test the live camera feed | `python -m ai_module.scripts.test_camera` |
| 4 | Live face detection | `python -m ai_module.scripts.detect_live` |
| 5 | Live detection + quality gate | `python -m ai_module.scripts.quality_live` |
| 6 | Register a student | `python -m ai_module.scripts.register_student --id ST101` |
| 7 | List registered students | `python -m ai_module.scripts.list_students` |
| 8 | Live recognition (single frame) | `python -m ai_module.scripts.recognize_live` |
| 9 | **Full stable pipeline (final AI program)** | `python -m ai_module.scripts.stable_live` |
| 10 | Run automated tests | `python -m pytest ai_module/tests -q` |

Other useful commands:

```powershell
python -m ai_module.scripts.test_camera --url http://PHONE_IP:4747/video   # override the camera URL
python -m ai_module.scripts.test_camera --index 1                            # override the camera index
python -m ai_module.scripts.register_student --id ST101 --overwrite          # re-register a student
python -m ai_module.scripts.list_students --delete ST101                     # delete a student's biometric data
```

**Typical first-time workflow:** `check_env` -> `test_camera` -> `detect_live` -> `quality_live` -> `register_student` -> `list_students` -> `recognize_live` -> `stable_live`.

**Before every camera run:** phone app open with the screen on, DroidCam Client closed, no browser tab on the stream, `(venv)` active.

---

## 6. File-by-file explanation

### 6.1 Core modules (`ai_module/`)

#### `config.py`
The single source of truth for settings. Other files import it as `from ai_module import config` instead of hard-coding numbers, so tuning never requires editing logic.

| Group | Settings | Meaning |
|---|---|---|
| Paths | `AI_MODULE_DIR`, `DATA_DIR`, `TMP_DIR`, `EMBEDDINGS_DIR` | Where data is stored. Built from the file's own location, so they work on any machine. |
| Camera | `CAMERA_INDEX`, `CAMERA_URL`, `CAMERA_WIDTH/HEIGHT`, reconnect attempts and delay | `get_camera_source()` returns the URL if set, otherwise the index. |
| Detection | `DET_SIZE`, `DET_THRESH` | Detector input size (smaller is faster but misses small faces) and minimum detector confidence. |
| Quality | `QUALITY_MIN_FACE_PX`, `QUALITY_MIN_DET_SCORE`, `QUALITY_MIN_BLUR`, brightness min/max, `QUALITY_MAX_YAW`, `QUALITY_MAX_ROLL_DEG`, `QUALITY_EDGE_MARGIN_PX` | Limits used by the quality gate. |
| Registration | `REG_NUM_SAMPLES`, `REG_MIN_SECONDS_BETWEEN`, `REG_MIN_CONSISTENCY`, `REG_MIN_SAMPLES_KEPT` | How many samples to collect and how strictly to filter them. |
| Recognition | `RECOG_THRESHOLD`, `RECOG_MIN_MARGIN` | Minimum similarity to accept a match, and the required gap to the second-best student. |
| Tracking | `TRACK_IOU_MIN`, `TRACK_MAX_MISSED`, `STABLE_WINDOW`, `STABLE_MIN_VOTES`, `STABLE_MIN_FRACTION` | Tracker overlap rule, track lifetime, and voting rules. |

> **Important:** the quality, registration, recognition and stability values are **starting values**, not proven or calibrated ones. They must be tuned with real test data (see Limitations).

---

#### `camera.py`
Wraps OpenCV's `cv2.VideoCapture` in a `Camera` class so the rest of the project never deals with backends, buffers or reconnection.

- **`Camera(source, width, height, max_reconnect_attempts, reconnect_delay)`**: `source` is either an integer index or a stream URL.
- **`open()`**: opens the device (using the DirectShow backend for integer indices on Windows), sets the resolution and a small buffer so frames are not stale, then reads up to 10 warm-up frames. Some devices return empty frames at first, so it only reports success after a real frame arrives.
- **`read()`**: returns `(True, frame)`. If a read fails it calls `_reconnect()`, which retries several times with a delay, and raises `CameraError` if the camera cannot be recovered. Callers can therefore handle one error type instead of checking return codes.
- **`release()`** and the context-manager methods (`__enter__`/`__exit__`) free the camera cleanly.
- **`CameraError`**: the custom exception for unrecoverable camera problems.

---

#### `face_detection.py`
Wraps InsightFace's `FaceAnalysis` (the `buffalo_l` pack) so no other file depends on InsightFace internals.

- **`DetectedFace`** (dataclass): one detected face.
  - `bbox`: `[x1, y1, x2, y2]` in pixels.
  - `score`: detector confidence. This is **not** a recognition probability.
  - `landmarks`: five points (left eye, right eye, nose, left mouth corner, right mouth corner).
  - `embedding`: the 512-number ArcFace vector, present only when embeddings are enabled.
  - `width` and `height` properties.
- **`FaceDetector(det_size, det_thresh, with_embeddings=False)`**: loads only the **detection** module by default (faster). With `with_embeddings=True` it also loads the **recognition** module (ArcFace). Runs on CPU.
- **`detect(frame_bgr)`**: runs the model on an OpenCV BGR frame and returns a list of `DetectedFace`. Embeddings are taken from `normed_embedding`, which is already scaled to length 1. That is what makes cosine similarity a simple dot product later.

---

#### `face_quality.py`
Decides whether a detected face is good enough to recognize. A tiny, blurry or turned face gives an unreliable embedding, which causes wrong matches, so bad faces are rejected early.

`assess_quality(frame, face)` returns a **`QualityResult`**: `passed` (bool), `reasons` (list of strings) and `metrics` (the measured numbers, useful for tuning).

Checks performed:

| Check | How it is measured | Reason text |
|---|---|---|
| Visibility | Box must be at least `QUALITY_EDGE_MARGIN_PX` from every frame edge | `cut off by frame edge` |
| Size | Face width in pixels | `too small` |
| Detector confidence | `face.score` | `low detection confidence` |
| Blur | **Variance of the Laplacian** of the grayscale crop. Sharp images have strong edges and so a high variance. The crop is resized to 112x112 first, so near and far faces are comparable. | `blurry` |
| Brightness | Mean gray level of the crop | `too dark` / `too bright` |
| Head turn (yaw) | Horizontal nose offset from the midpoint of the eyes, divided by the eye distance. Near 0 when facing the camera, and independent of distance. | `head turned` |
| Head tilt (roll) | Angle of the line between the eyes | `head tilted` |

The pose estimate is an approximation from 5 landmarks, not true 3D pose. It is enough for a pass/fail gate.

---

#### `embedding_manager.py`
The **only** file that reads or writes stored embeddings. Keeping storage in one place means a later move to a database or encrypted storage changes only this file.

Each student is one file, `data/embeddings/<student_id>.npz`, containing:
- `mean`: the representative embedding (L2-normalized, shape `(512,)`).
- `samples`: the individual sample embeddings (shape `(N, 512)`).

Functions:
- `save_student(student_id, samples)`: validates shape, computes and normalizes the mean, writes the file.
- `load_student(student_id)`: returns `(mean, samples)`.
- `load_all()`: returns `{student_id: mean}` for every registered student. This is the "gallery" used by recognition.
- `list_students()`, `student_exists(student_id)`.
- `delete_student(student_id)`: removes a student's biometric data. This supports **withdrawal of consent**.
- `_validate_id()`: allows only letters, digits, `_` and `-` (1 to 32 characters). This also prevents path tricks such as `../` in an ID.

Only embeddings are stored. **No face photos are saved.** Embeddings are still biometric data and are treated as sensitive.

---

#### `face_registration.py`
Builds a student's registration from several good samples.

- **`RegistrationSession(student_id, target, min_gap_sec)`**: fed one frame at a time through `process(frame, faces)`. It returns a **`RegistrationStatus`** (`collected`, `target`, `message`, `done`) that the script shows on screen.
- Per frame it requires: exactly **one** face in view, the face passes the quality gate, an embedding is available, and at least `REG_MIN_SECONDS_BETWEEN` has passed since the last capture. The time gap makes the samples differ slightly (small head movements), which gives a more robust registration than ten identical frames.
- **`finish()`**: after collection it averages all samples into a mean, re-normalizes it, and computes each sample's cosine similarity to that mean. Samples below `REG_MIN_CONSISTENCY` are dropped (for example, if another person stepped into view). If fewer than `REG_MIN_SAMPLES_KEPT` remain, registration **fails** instead of storing a weak template. It logs the min and max similarity so you can see how consistent the samples were.
- **`save()`**: runs `finish()` and, if successful, stores the kept samples through `embedding_manager`.

---

#### `face_recognition.py`
Decides who a face is, or whether it is nobody.

- **`FaceRecognizer(gallery, threshold, min_margin)`**: stacks all registered mean embeddings into one matrix so a single matrix multiplication compares a face against every student.
- **`match(embedding)`** computes cosine similarity (a dot product, since vectors are unit length) and returns a **`MatchResult`** with one of four statuses:

| Status | Meaning |
|---|---|
| `recognized` | Best score is at least the threshold **and** beats the second-best student by at least `RECOG_MIN_MARGIN`. |
| `unknown` | Best score is below the threshold. No identity is assigned. |
| `ambiguous` | Two students score nearly the same. No identity is assigned. |
| `no_gallery` | No students are registered. |

`best_id` and `best_score` are kept even for rejected matches, for debugging.

> A cosine similarity is a **score, not a probability**. A score of 0.60 does not mean "60% sure". The threshold must come from measured genuine and impostor comparisons and is not universal.

---

#### `face_tracking.py`
Makes recognition stable across frames, so a single lucky or unlucky frame never decides anything.

- **`iou(a, b)`**: Intersection over Union, meaning how much two boxes overlap (0 to 1).
- **`Track`** (dataclass): one tracked face, with a `track_id`, current `bbox`, a `missed` counter, and a rolling `history` of its last `STABLE_WINDOW` recognition results.
  - `add_observation(status, student_id, score)` appends a result and recomputes the stable identity.
  - **Voting rule:** a student becomes the track's `stable_id` only if they were recognized at least `STABLE_MIN_VOTES` times **and** in at least `STABLE_MIN_FRACTION` of the window. `unknown` and `ambiguous` frames count against confirmation. `stable_score` is the average score of the winning votes.
  - `votes_for_best()` gives the current leading student and its vote count, for on-screen display.
- **`FaceTracker`**: `update(bboxes)` matches new detections to existing tracks by IoU, taking the best overlaps first. Unmatched detections start new tracks. Tracks unmatched for more than `TRACK_MAX_MISSED` frames are deleted. It returns one `Track` per detection, in the same order.

---

#### `attendance_recognition.py`
The main pipeline that ties every module together.

**`AttendancePipeline(detector, recognizer, tracker)`**, with `process(frame)` returning `(views, events)`:

1. **Detect** faces and **track** them.
2. For each face run the **quality gate**. Only faces that pass are recognized, and their result is added to the track's votes. Rejected frames add **no** votes, so a brief head turn does not reset a track.
3. **Conflict rule:** if two tracks in the same frame both claim the same student, only the stronger one keeps the identity (the other is marked `conflict`). One student cannot be two people.
4. **Assign a display state** per face: `low_quality`, `unknown`, `ambiguous`, `recognizing` (right so far, still collecting votes), `confirmed`, or `conflict`.
5. **Emit one event per student per session.** When a student is confirmed for the first time, an event is produced and the student is remembered in `emitted`. They produce no further events, even if they leave and return.

Event format produced (a Python dict, printed by `stable_live.py`):

```json
{
  "student_id": "ST101",
  "similarity": 0.7123,
  "status": "recognized",
  "source": "face_recognition",
  "timestamp": "2026-12-16T10:30:00"
}
```

`similarity` is the average cosine score of the winning votes. It is a score, not a probability. `reset_session()` clears `emitted` and the tracks to start a new attendance session.

---

### 6.2 Runnable scripts (`ai_module/scripts/`)

#### `check_env.py`
Environment sanity check. Prints the Python version and platform, tries to import `numpy`, `cv2`, `onnxruntime` and `insightface` (reporting each version or the failure), and lists the ONNX Runtime providers. With `--load-model` it also initializes `buffalo_l` (downloading it on first run). Expect `CPUExecutionProvider`.

#### `list_cameras.py`
Probes camera indices `0` to `9` (change with `--max-index`) using DirectShow. For each one that opens, it reads a frame, prints the resolution and mean brightness, and saves a snapshot to `data/tmp/` so you can see which index is the phone. With `--url` it also tests a direct stream URL. Avoids assuming the DroidCam index is always 0 or 1.

#### `test_camera.py`
Live camera preview using the `Camera` class. Shows the resolution and FPS. The source comes from `--url`, then `--index`, then `config.get_camera_source()`. Keys: `q` quit, `s` save a snapshot. If the camera is lost, it prints a message instead of crashing.

#### `detect_live.py`
Live face detection. Draws a green box per face with its detector confidence and pixel size, red dots on the five landmarks, and the face count and detection time in ms. Used to see how distance, lighting and head angle affect detection. Keys: `q` quit, `s` snapshot.

#### `quality_live.py`
Live detection plus the quality gate. A **green box** with "OK" means the face passes. A **red box** lists the reasons it was rejected. Under each face it shows the live numbers (size, score, blur, brightness, yaw, roll). This is the tool for tuning the `QUALITY_*` thresholds against your own camera and room. Keys: `q` quit, `s` snapshot.

#### `register_student.py`
Registers one student from the live camera.

```powershell
python -m ai_module.scripts.register_student --id ST101
```

1. Refuses to overwrite an existing student unless `--overwrite` is given.
2. Asks for **explicit consent** (`yes`). Anything else cancels. Only register people who have given informed consent.
3. Loads the detector with embeddings enabled and collects `REG_NUM_SAMPLES` good samples, with on-screen progress and messages (`No face visible`, `Only ONE person in view`, `Rejected: ...`).
4. Filters inconsistent samples, then saves via `embedding_manager`. Prints `SUCCESS` or `FAILED`.

Tip: turn your head only a few degrees between captures, in steady light, with nobody else in view.

#### `list_students.py`
Lists registered students and their sample counts. With `--delete <id>` it deletes that student's stored biometric data (for withdrawal of consent or data cleanup).

#### `recognize_live.py`
Single-frame live recognition, mainly for learning and for looking at raw scores. Box colors: green = recognized, orange = ambiguous, red = unknown, gray = low quality. Under each face it shows the best match, its score and the second-best score. Labels can flicker because each frame is decided on its own. That is the problem `stable_live.py` solves.

#### `stable_live.py`
**The complete AI pipeline.** Runs `AttendancePipeline` on the live feed. Box colors: green = confirmed, yellow = collecting votes (`ST101? 3/5 votes`), orange = ambiguous, red = unknown, magenta = conflict, gray = low quality. Each face shows its track ID (`#1`). The top of the screen shows face count, active tracks, processing time, and who is marked present. Each new confirmation prints one `EVENT: {...}` line in the terminal. Keys: `q` quit, `r` reset the session (so events can fire again).

---

### 6.3 Tests (`ai_module/tests/`)

#### `test_tracking.py`
Camera-free unit tests, run with `python -m pytest ai_module/tests -q`:
- the same face keeps its track ID between frames,
- a track disappears after too many missed frames,
- a student is not confirmed until the required number of votes is reached,
- alternating recognized/unknown frames never reach confirmation.

---

## 7. Suggested manual tests for `stable_live.py`

1. **One event only:** stay in view for 30 seconds. Exactly one `EVENT` line prints.
2. **Leave and return:** walk out and back. A new track ID appears, but no second event.
3. **Reset:** press `r`. The event fires again (simulates a new session).
4. **Short dropout:** cover the face for 1 second. If a new `#` ID appears afterwards, increase `TRACK_MAX_MISSED`.
5. **Head turn:** the box turns gray and the confirmed identity should not flip to unknown.
6. **Unknown person walking past:** their box must never turn green.

---

## 8. Privacy and data handling

- **Informed consent** is required before registration. The script asks for it.
- **Only embeddings are stored.** No face images are saved by registration. Snapshots created by pressing `s` go to `data/tmp/`. Delete them when finished.
- **Biometric data stays out of Git.** Everything under `ai_module/data/` is git-ignored, as are model weights, `.npy`/`.npz`/`.onnx` files, the virtual environment, and `.env`.
- **Withdrawal of consent:** `python -m ai_module.scripts.list_students --delete <id>` removes a student's data.
- **Retention:** keep embeddings only while the student is enrolled, and delete them when they leave or withdraw consent.
- **Manual alternative:** a failed recognition is **not** proof of absence. Teachers must be able to review and mark attendance manually (handled by the backend and frontend).
- **No liveness detection.** A photo or video of a registered person may be accepted. Do not claim anti-spoofing protection.

Recommended `.gitignore`:

```gitignore
venv/
.venv/
__pycache__/
*.pyc
.pytest_cache/

# Biometric and runtime data: NEVER commit
ai_module/data/*
!ai_module/data/.gitkeep
*.npy
*.npz

# Model weights
ai_module/models/*
!ai_module/models/.gitkeep
*.onnx

# Secrets and logs
.env
*.log

.vscode/
.idea/
```

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `venv\Scripts\Activate.ps1` not found | The venv was created in a different folder. Run `py -3.11 -m venv venv` inside `SmartAttend/`. |
| "Running scripts is disabled" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `No module named ai_module...` | Run from the repo root with `python -m ...`. Check that `__init__.py` exists in `ai_module/` and `ai_module/scripts/`. |
| `cannot import name 'embedding_manager'` | `embedding_manager.py` is missing from `ai_module/` (not `scripts/`). |
| `SyntaxError` in `config.py` | Stray text was pasted into the file. Commands must be typed in the terminal, not the editor. |
| "DroidCam is Busy or Unavailable" | Another client holds the stream. Close DroidCam Client, browser tabs and any open video windows, then restart the phone app. |
| `Connection ... failed: Error number -138` | The phone is unreachable. Check the app is open, the IP is current, and both devices are on the same Wi-Fi. |
| No camera index opens | The DroidCam virtual camera needs DroidCam Client connected. Use the `CAMERA_URL` method instead. |
| Registration stuck on `Rejected: ...` | Read the reason (too small, dark, blurry, head turned) and fix it. |
| `FAILED: not enough consistent samples` | Retry in steady light with small head movements and nobody else in view. |

---

## 10. Limitations

- **Thresholds are provisional.** The recognition threshold and quality limits are starting values and have **not** been calibrated. Calibration needs genuine and impostor comparisons from several consenting people.
- **No accuracy figures are claimed.** Recognition accuracy, FAR, FRR and FPS have not yet been measured in a formal evaluation.
- **No liveness or anti-spoofing** checks.
- **Multi-person behavior** (several faces, conflict handling, ambiguity) is implemented, but should be verified with real people before being relied on.
- **IoU tracking** can swap IDs if two faces cross or overlap heavily.
- **CPU only.** Recognition runs on every frame. Frame skipping may be needed on slower machines.
- **Embeddings are stored unencrypted** in `.npz` files (prototype). Move to encrypted or database storage before any real deployment.
- **Windows-specific:** `camera.py` uses the DirectShow backend for integer camera indices.

## 11. Planned work

- `evaluation/` scripts: genuine/impostor score distributions, threshold calibration, FAR/FRR and FPS measurement.
- Backend integration (event delivery), handled by the backend team using the event format in section 6.1.
- Encrypted storage and a retention/deletion policy document.
