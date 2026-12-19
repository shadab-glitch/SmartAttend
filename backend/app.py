# app.py
# This is the web server of our attendance project.
# Other parts (camera code, dashboard) send requests to the URLs below,
# and this file checks the request and talks to the database.
#
# Run it with:  python app.py
# Then open:    http://127.0.0.1:5000/api/health

import os
import re
from datetime import datetime, date

import numpy as np
from dotenv import load_dotenv

load_dotenv()  # reads passwords and settings from the .env file

from flask import Flask, jsonify, request
from flask.json.provider import DefaultJSONProvider
from werkzeug.security import generate_password_hash, check_password_hash

import attendance_db as db      # students, subjects, sessions, marking
import extra_db as xdb          # users, percentages, notifications
import notifications
from auth import make_token, login_required, current_user

# If a student's attendance goes below this percent, we send a warning
LOW_THRESHOLD = float(os.getenv("LOW_ATTENDANCE_THRESHOLD", "75"))

# The face module only allows these characters in a student id, so roll numbers must match.
ROLL_NO_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,30}$")

# Ignore recognition events with a similarity below this. 0 = trust the face module's own threshold.
# Its thresholds are not calibrated yet, so raise this only after testing with real faces.
MIN_EVENT_SIMILARITY = float(os.getenv("MIN_EVENT_SIMILARITY", "0"))


class MyJSONProvider(DefaultJSONProvider):
    """MySQL gives us dates as Python objects, but JSON can't hold those.
    This turns them into normal text like 2026-12-14 10:00:00."""

    @staticmethod
    def default(obj):
        if isinstance(obj, datetime):
            return obj.isoformat(sep=" ")
        if isinstance(obj, date):
            return obj.isoformat()
        return DefaultJSONProvider.default(obj)


def get_json_fields(*required_fields):
    """Read the JSON sent by the client and make sure the needed fields are there.
    If something is missing we raise an error, and the 400 handler below sends it back."""
    data = request.get_json(silent=True) or {}
    missing = [f for f in required_fields if data.get(f) in (None, "")]
    if missing:
        raise ValueError("Missing field(s): " + ", ".join(missing))
    return data


def create_app():
    app = Flask(__name__)
    app.json = MyJSONProvider(app)

    # make the tables if they are not there yet
    db.init_db()
    xdb.init_backend_tables()

    # ------------------------------------------------------------
    # Error handling: every error goes back as JSON, not an HTML page
    # ------------------------------------------------------------
    @app.errorhandler(ValueError)
    def handle_bad_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(404)
    def handle_not_found(error):
        return jsonify(error="Not found"), 404

    @app.errorhandler(Exception)
    def handle_crash(error):
        app.logger.exception(error)  # full details only in our terminal
        return jsonify(error="Server error"), 500

    # Quick check that the server is alive
    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    # ------------------------------------------------------------
    # Login and users
    # ------------------------------------------------------------
    @app.post("/api/auth/register")
    def register():
        data = get_json_fields("username", "password")

        if len(data["password"]) < 8:
            raise ValueError("Password must be at least 8 characters")

        if xdb.count_users() == 0:
            # very first account ever, so it becomes the admin
            role = "admin"
        else:
            # after that only an admin is allowed to create users
            caller = current_user()
            if not caller or caller["role"] != "admin":
                return jsonify(error="Only an admin can create users"), 403
            role = data.get("role", "teacher")
            if role not in ("admin", "teacher"):
                raise ValueError("Role must be admin or teacher")

        if xdb.get_user(data["username"]):
            raise ValueError("Username already taken")

        # we save a hash of the password, never the real password
        user_id = xdb.create_user(
            data["username"], generate_password_hash(data["password"]), role)
        return jsonify(user_id=user_id, username=data["username"], role=role), 201

    @app.post("/api/auth/login")
    def login():
        data = get_json_fields("username", "password")
        user = xdb.get_user(data["username"])

        # same message for wrong username and wrong password on purpose
        if not user or not check_password_hash(user["password_hash"], data["password"]):
            return jsonify(error="Wrong username or password"), 401

        # the client sends this token with every later request
        return jsonify(token=make_token(user), role=user["role"])

    # ------------------------------------------------------------
    # Students
    # ------------------------------------------------------------
    @app.get("/api/students")
    @login_required()
    def list_students():
        return jsonify(db.get_students())

    @app.post("/api/students")
    @login_required(roles=["admin"])
    def add_student():
        data = get_json_fields("roll_no", "name")
        if not ROLL_NO_PATTERN.match(str(data["roll_no"])):
            raise ValueError("Roll number may only have letters, digits, _ and - "
                             "(max 30), so it matches the face recognition module")
        student_id = db.add_student(data["roll_no"], data["name"], data.get("email"))
        return jsonify(student_id=student_id), 201

    @app.delete("/api/students/<int:student_id>")
    @login_required(roles=["admin"])
    def remove_student(student_id):
        if not xdb.student_exists(student_id):
            return jsonify(error="Student not found"), 404
        # student is only hidden, so old attendance records stay safe
        db.remove_student(student_id)
        return jsonify(removed=True)

    # ------------------------------------------------------------
    # Face embeddings (used by the face recognition part)
    # ------------------------------------------------------------
    @app.put("/api/students/<int:student_id>/embedding")
    @login_required(roles=["admin"])
    def save_embedding(student_id):
        data = get_json_fields("embedding")
        if not xdb.student_exists(student_id):
            return jsonify(error="Student not found"), 404
        if not isinstance(data["embedding"], list) or len(data["embedding"]) < 2:
            raise ValueError("embedding must be a list of numbers")
        db.save_embedding(student_id, np.array(data["embedding"], dtype=np.float32))
        return jsonify(saved=True)

    @app.get("/api/embeddings")
    @login_required()
    def get_embeddings():
        # the recognition code loads all faces from here when it starts
        faces = []
        for student_id, name, embedding in db.get_all_embeddings():
            faces.append({
                "student_id": student_id,
                "name": name,
                "embedding": embedding.tolist(),
            })
        return jsonify(faces)

    # ------------------------------------------------------------
    # Subjects
    # ------------------------------------------------------------
    @app.get("/api/subjects")
    @login_required()
    def list_subjects():
        return jsonify(db.get_subjects())

    @app.post("/api/subjects")
    @login_required(roles=["admin"])
    def add_subject():
        data = get_json_fields("code", "name")
        subject_id = db.add_subject(data["code"], data["name"])
        return jsonify(subject_id=subject_id), 201

    # ------------------------------------------------------------
    # Sessions (one session = one class)
    # ------------------------------------------------------------
    @app.post("/api/sessions")
    @login_required()
    def start_session():
        data = get_json_fields("subject_id")
        if not xdb.subject_exists(data["subject_id"]):
            return jsonify(error="Subject not found"), 404
        session_id = db.start_session(data["subject_id"])
        return jsonify(session_id=session_id), 201

    @app.post("/api/sessions/<int:session_id>/end")
    @login_required()
    def end_session(session_id):
        session = xdb.get_session(session_id)
        if not session:
            return jsonify(error="Session not found"), 404
        if session["status"] != "open":
            return jsonify(error="Session already closed"), 409

        # everyone who was not seen becomes absent
        absent_count = db.end_session(session_id)
        # then we create the absent / low attendance notifications
        new_notifications = notifications.generate_for_session(session_id, LOW_THRESHOLD)
        return jsonify(marked_absent=absent_count,
                       notifications_created=new_notifications)

    @app.get("/api/sessions/<int:session_id>/attendance")
    @login_required()
    def session_attendance(session_id):
        if not xdb.get_session(session_id):
            return jsonify(error="Session not found"), 404
        return jsonify(db.get_session_attendance(session_id))

    # ------------------------------------------------------------
    # Marking attendance
    # ------------------------------------------------------------
    @app.post("/api/attendance/mark")
    @login_required()
    def mark_attendance():
        data = get_json_fields("session_id", "student_id")

        if db.mark_present(data["student_id"], data["session_id"]):
            return jsonify(marked=True), 201

        # Not an error. The camera sees the same face again and again,
        # so "already marked" happens all the time.
        return jsonify(
            marked=False,
            reason="Already marked, session closed, or student inactive"), 200

    @app.post("/api/attendance/event")
    @login_required()
    def recognition_event():
        """Receives one event from the face recognition module (ai_module).
        Its 'student_id' (like "ST101") is our roll_no, not our numeric student_id.
        The backend decides what counts: only 'recognized' events for an open session."""
        data = get_json_fields("session_id", "student_id", "status")
        roll_no = str(data["student_id"]).strip()

        similarity = data.get("similarity")
        if similarity is not None:
            if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
                raise ValueError("similarity must be a number")
            similarity = float(similarity)
        source = str(data.get("source") or "face_recognition")[:30]

        session = xdb.get_session(data["session_id"])
        if not session:
            return jsonify(error="Session not found"), 404

        def refused(reason):
            # not an error: the camera may send events we choose to ignore
            return jsonify(marked=False, reason=reason), 200

        if data["status"] != "recognized":
            return refused(f"Event status is '{data['status']}', only 'recognized' counts")
        if MIN_EVENT_SIMILARITY > 0 and (similarity is None or similarity < MIN_EVENT_SIMILARITY):
            return refused(f"Similarity is below the minimum of {MIN_EVENT_SIMILARITY:g}")
        if session["status"] != "open":
            return refused("Session is closed")

        student = xdb.get_student_by_roll(roll_no)
        if not student or not student["active"]:
            return refused(f"No active student with roll number {roll_no}")

        if db.mark_present(student["student_id"], data["session_id"], similarity, source):
            return jsonify(marked=True, student=student["name"]), 201
        return refused("Already marked present in this session")

    @app.put("/api/attendance/override")
    @login_required()
    def override_attendance():
        # for when the teacher wants to fix a mistake by hand
        data = get_json_fields("session_id", "student_id", "status")

        if data["status"] not in ("present", "absent"):
            raise ValueError("status must be present or absent")
        if not xdb.get_session(data["session_id"]):
            return jsonify(error="Session not found"), 404
        if not xdb.student_exists(data["student_id"]):
            return jsonify(error="Student not found"), 404

        xdb.override_status(data["student_id"], data["session_id"], data["status"])
        return jsonify(updated=True)

    # ------------------------------------------------------------
    # Attendance percentages (used by the dashboard)
    # ------------------------------------------------------------
    def get_subject_from_url():
        # optional, e.g. /api/analytics/report?subject_id=1
        return request.args.get("subject_id", type=int)

    @app.get("/api/analytics/report")
    @login_required()
    def attendance_report():
        return jsonify(xdb.attendance_report(get_subject_from_url()))

    @app.get("/api/analytics/students/<int:student_id>")
    @login_required()
    def student_report(student_id):
        summary = xdb.student_summary(student_id, get_subject_from_url())
        if summary is None:
            return jsonify(error="Student not found"), 404
        return jsonify(summary)

    @app.get("/api/analytics/defaulters")
    @login_required()
    def defaulters():
        # students below the limit, e.g. /api/analytics/defaulters?threshold=80
        threshold = request.args.get("threshold", default=LOW_THRESHOLD, type=float)
        students = xdb.defaulters(threshold, get_subject_from_url())
        return jsonify(threshold=threshold, students=students)

    # ------------------------------------------------------------
    # Notifications
    # ------------------------------------------------------------
    @app.get("/api/notifications")
    @login_required()
    def list_notifications():
        only_unread = request.args.get("unread") == "1"
        student_id = request.args.get("student_id", type=int)
        return jsonify(xdb.get_notifications(only_unread, student_id))

    @app.put("/api/notifications/<int:notification_id>/read")
    @login_required()
    def read_notification(notification_id):
        if not xdb.mark_notification_read(notification_id):
            return jsonify(error="Notification not found"), 404
        return jsonify(read=True)

    return app


if __name__ == "__main__":
    # debug=True restarts the server on every code change.
    # Turn it off if we ever deploy this for real.
    create_app().run(debug=True, port=5000)
