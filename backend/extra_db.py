"""
extra_db.py - extra tables and queries for the backend:
users, notifications, attendance calculations, manual override.
Builds on attendance_db.py (same database connection).
"""
from attendance_db import _run, _now


def init_backend_tables():
    _run("""CREATE TABLE IF NOT EXISTS users (
        user_id       INT AUTO_INCREMENT PRIMARY KEY,
        username      VARCHAR(50)  NOT NULL UNIQUE,
        password_hash VARCHAR(255) NOT NULL,
        role          VARCHAR(20)  NOT NULL DEFAULT 'teacher',
        created_at    DATETIME     NOT NULL
    )""")
    _run("""CREATE TABLE IF NOT EXISTS notifications (
        id         INT AUTO_INCREMENT PRIMARY KEY,
        student_id INT NOT NULL,
        session_id INT NOT NULL,
        kind       VARCHAR(30)  NOT NULL,
        message    VARCHAR(255) NOT NULL,
        is_read    TINYINT(1)   NOT NULL DEFAULT 0,
        created_at DATETIME     NOT NULL,
        UNIQUE KEY uq_notif (student_id, session_id, kind),  -- no duplicate notifications
        FOREIGN KEY (student_id) REFERENCES students(student_id),
        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
    )""")


# ---------------- Users ----------------
def count_users():
    row, _, _ = _run("SELECT COUNT(*) AS n FROM users", fetch="one")
    return row["n"]


def create_user(username, password_hash, role="teacher"):
    _, new_id, _ = _run(
        "INSERT INTO users (username, password_hash, role, created_at) VALUES (%s,%s,%s,%s)",
        (username, password_hash, role, _now()))
    return new_id


def get_user(username):
    row, _, _ = _run("SELECT * FROM users WHERE username = %s", (username,), fetch="one")
    return row


# ---------------- Lookups ----------------
def get_session(session_id):
    row, _, _ = _run(
        """SELECT se.*, sub.name AS subject_name, sub.code AS subject_code
           FROM sessions se JOIN subjects sub ON sub.subject_id = se.subject_id
           WHERE se.session_id = %s""", (session_id,), fetch="one")
    return row


def subject_exists(subject_id):
    row, _, _ = _run("SELECT 1 AS ok FROM subjects WHERE subject_id = %s", (subject_id,), fetch="one")
    return row is not None


def student_exists(student_id):
    row, _, _ = _run("SELECT 1 AS ok FROM students WHERE student_id = %s AND active = 1",
                     (student_id,), fetch="one")
    return row is not None


def get_student_by_roll(roll_no):
    """Find a student by roll number (the face module calls this its 'student_id')."""
    row, _, _ = _run("SELECT student_id, name, active FROM students WHERE roll_no = %s",
                     (roll_no,), fetch="one")
    return row


# ---------------- Manual correction ----------------
def override_status(student_id, session_id, status):
    """Teacher fixes a mistake (present <-> absent). Inserts or updates."""
    _run("""INSERT INTO attendance (session_id, student_id, status, marked_at)
            VALUES (%s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE status = VALUES(status), marked_at = VALUES(marked_at)""",
         (session_id, student_id, status, _now()))


# ---------------- Attendance calculations ----------------
def attendance_report(subject_id=None):
    """Per active student: total sessions, present count, percentage.
    Only CLOSED sessions count, so a class still running doesn't distort numbers."""
    extra = "AND se.subject_id = %s" if subject_id else ""
    params = (subject_id,) if subject_id else ()
    rows, _, _ = _run(f"""
        SELECT st.student_id, st.roll_no, st.name,
               COUNT(a.id) AS total,
               COALESCE(SUM(a.status = 'present'), 0) AS present
        FROM students st
        LEFT JOIN (attendance a JOIN sessions se
                   ON se.session_id = a.session_id AND se.status = 'closed' {extra})
               ON a.student_id = st.student_id
        WHERE st.active = 1
        GROUP BY st.student_id, st.roll_no, st.name
        ORDER BY st.roll_no""", params, fetch="all")
    for r in rows:
        r["total"] = int(r["total"])
        r["present"] = int(r["present"])
        r["percentage"] = round(100.0 * r["present"] / r["total"], 2) if r["total"] else None
    return rows


def student_summary(student_id, subject_id=None):
    for r in attendance_report(subject_id):
        if r["student_id"] == student_id:
            return r
    return None


def defaulters(threshold, subject_id=None):
    """Students with at least one class and percentage below the threshold."""
    return [r for r in attendance_report(subject_id)
            if r["percentage"] is not None and r["percentage"] < threshold]


def session_absentees(session_id):
    rows, _, _ = _run(
        """SELECT st.student_id, st.name, st.email
           FROM attendance a JOIN students st ON st.student_id = a.student_id
           WHERE a.session_id = %s AND a.status = 'absent'""", (session_id,), fetch="all")
    return rows


# ---------------- Notifications ----------------
def create_notification(student_id, session_id, kind, message):
    """Returns True if created, False if this notification already exists."""
    _, _, count = _run(
        "INSERT IGNORE INTO notifications (student_id, session_id, kind, message, created_at) "
        "VALUES (%s,%s,%s,%s,%s)", (student_id, session_id, kind, message, _now()))
    return count == 1


def get_notifications(unread_only=False, student_id=None):
    conds, params = [], []
    if unread_only:
        conds.append("n.is_read = 0")
    if student_id:
        conds.append("n.student_id = %s")
        params.append(student_id)
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    rows, _, _ = _run(
        f"""SELECT n.id, n.student_id, st.roll_no, st.name, n.session_id, n.kind,
                   n.message, n.is_read, n.created_at
            FROM notifications n JOIN students st ON st.student_id = n.student_id
            {where} ORDER BY n.created_at DESC, n.id DESC""", tuple(params), fetch="all")
    return rows


def mark_notification_read(notification_id):
    _, _, count = _run("UPDATE notifications SET is_read = 1 WHERE id = %s", (notification_id,))
    return count == 1
