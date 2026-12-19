"""
attendance_db.py  -  MySQL version (Person 2)
Same public functions as the SQLite version, so teammates change nothing.
Needs:  pip install mysql-connector-python python-dotenv numpy pandas
"""
import os
from datetime import datetime

import mysql.connector
from mysql.connector import errors as mysql_errors
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")   # always the .env next to this file

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", "3306")),
    "user":     os.getenv("DB_USER", "attendance_user"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "attendance_db"),
}


# ---------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------
def _connect():
    return mysql.connector.connect(**DB_CONFIG)


def _run(sql, params=(), fetch=None, many_statements=False):
    """Run one query on a fresh connection and commit.
    fetch = None | 'one' | 'all'.  Returns (result, lastrowid, rowcount)."""
    conn = _connect()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        result = None
        if fetch == "one":
            result = cur.fetchone()
        elif fetch == "all":
            result = cur.fetchall()
        conn.commit()
        return result, cur.lastrowid, cur.rowcount
    finally:
        conn.close()


def _now():
    return datetime.now()


# ---------------------------------------------------------------
# STEP 1: Schema
# ---------------------------------------------------------------
def _ensure_column(table, column, definition):
    """Add a column to an existing table if it is missing (so old databases upgrade safely)."""
    row, _, _ = _run(
        "SELECT COUNT(*) AS n FROM information_schema.columns "
        "WHERE table_schema = DATABASE() AND table_name = %s AND column_name = %s",
        (table, column), fetch="one")
    if row["n"] == 0:
        _run(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    """Create all tables. Safe to call many times."""
    statements = [
        """CREATE TABLE IF NOT EXISTS students (
            student_id INT AUTO_INCREMENT PRIMARY KEY,
            roll_no    VARCHAR(30)  NOT NULL UNIQUE,
            name       VARCHAR(100) NOT NULL,
            email      VARCHAR(120),
            embedding  BLOB,
            active     TINYINT(1)   NOT NULL DEFAULT 1,
            created_at DATETIME     NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS subjects (
            subject_id INT AUTO_INCREMENT PRIMARY KEY,
            code       VARCHAR(30)  NOT NULL UNIQUE,
            name       VARCHAR(100) NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS sessions (
            session_id INT AUTO_INCREMENT PRIMARY KEY,
            subject_id INT NOT NULL,
            started_at DATETIME NOT NULL,
            ended_at   DATETIME NULL,
            status     VARCHAR(10) NOT NULL DEFAULT 'open',
            FOREIGN KEY (subject_id) REFERENCES subjects(subject_id)
        )""",
        """CREATE TABLE IF NOT EXISTS attendance (
            id         INT AUTO_INCREMENT PRIMARY KEY,
            session_id INT NOT NULL,
            student_id INT NOT NULL,
            status     VARCHAR(10) NOT NULL,
            marked_at  DATETIME NOT NULL,
            UNIQUE KEY uq_session_student (session_id, student_id),
            FOREIGN KEY (session_id) REFERENCES sessions(session_id),
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )""",
    ]
    for s in statements:
        _run(s)
    # added later: how sure the face module was, and where the mark came from
    _ensure_column("attendance", "similarity", "FLOAT NULL")
    _ensure_column("attendance", "source", "VARCHAR(30) NULL")


# ===============================================================
# PUBLIC API
# ===============================================================

# ---------- Students ----------
def add_student(roll_no, name, email=None, embedding=None):
    """Add a student. Returns the new student_id."""
    blob = np.asarray(embedding, dtype=np.float32).tobytes() if embedding is not None else None
    try:
        _, new_id, _ = _run(
            "INSERT INTO students (roll_no, name, email, embedding, created_at) "
            "VALUES (%s, %s, %s, %s, %s)", (roll_no, name, email, blob, _now()))
        return new_id
    except mysql_errors.IntegrityError:
        raise ValueError(f"Roll number {roll_no} already exists")


def remove_student(student_id):
    """Soft delete: student hidden, old attendance kept.
    Their stored face embedding is deleted (withdrawal of consent)."""
    _run("UPDATE students SET active = 0, embedding = NULL WHERE student_id = %s", (student_id,))


def get_students():
    rows, _, _ = _run(
        "SELECT student_id, roll_no, name, email FROM students "
        "WHERE active = 1 ORDER BY roll_no", fetch="all")
    return rows


# ---------- Embeddings (Person 1) ----------
def save_embedding(student_id, embedding):
    blob = np.asarray(embedding, dtype=np.float32).tobytes()
    _run("UPDATE students SET embedding = %s WHERE student_id = %s", (blob, student_id))


def get_all_embeddings():
    """[(student_id, name, numpy_embedding), ...] for active students."""
    rows, _, _ = _run(
        "SELECT student_id, name, embedding FROM students "
        "WHERE active = 1 AND embedding IS NOT NULL", fetch="all")
    return [(r["student_id"], r["name"], np.frombuffer(bytes(r["embedding"]), dtype=np.float32))
            for r in rows]


# ---------- Subjects ----------
def add_subject(code, name):
    try:
        _, new_id, _ = _run("INSERT INTO subjects (code, name) VALUES (%s, %s)", (code, name))
        return new_id
    except mysql_errors.IntegrityError:
        raise ValueError(f"Subject code {code} already exists")


def get_subjects():
    rows, _, _ = _run("SELECT * FROM subjects", fetch="all")
    return rows


# ---------- Sessions ----------
def start_session(subject_id):
    _, new_id, _ = _run(
        "INSERT INTO sessions (subject_id, started_at) VALUES (%s, %s)",
        (subject_id, _now()))
    return new_id


def mark_present(student_id, session_id, similarity=None, source=None):
    """True if newly marked; False if duplicate, closed session or inactive student.
    similarity and source are optional extras saved for later review."""
    session, _, _ = _run("SELECT status FROM sessions WHERE session_id = %s",
                         (session_id,), fetch="one")
    if session is None or session["status"] != "open":
        return False
    student, _, _ = _run("SELECT 1 AS ok FROM students WHERE student_id = %s AND active = 1",
                         (student_id,), fetch="one")
    if student is None:
        return False
    try:
        _run("INSERT INTO attendance (session_id, student_id, status, marked_at, similarity, source) "
             "VALUES (%s, %s, 'present', %s, %s, %s)",
             (session_id, student_id, _now(), similarity, source))
        return True
    except mysql_errors.IntegrityError:      # UNIQUE key blocks duplicates
        return False


def end_session(session_id):
    """Close session, mark unseen students absent. Returns number marked absent."""
    session, _, _ = _run("SELECT status FROM sessions WHERE session_id = %s",
                         (session_id,), fetch="one")
    if session is None or session["status"] != "open":
        return 0
    _, _, absent_count = _run(
        """INSERT INTO attendance (session_id, student_id, status, marked_at)
           SELECT %s, s.student_id, 'absent', %s
           FROM students s
           WHERE s.active = 1
             AND NOT EXISTS (SELECT 1 FROM attendance a
                             WHERE a.session_id = %s AND a.student_id = s.student_id)""",
        (session_id, _now(), session_id))
    _run("UPDATE sessions SET status = 'closed', ended_at = %s WHERE session_id = %s",
         (_now(), session_id))
    return absent_count


# ---------- Reading data (Person 3) ----------
def get_session_attendance(session_id):
    rows, _, _ = _run(
        """SELECT st.roll_no, st.name, a.status, a.marked_at, a.similarity, a.source
           FROM attendance a JOIN students st ON st.student_id = a.student_id
           WHERE a.session_id = %s ORDER BY st.roll_no""", (session_id,), fetch="all")
    return rows


def get_attendance_dataframe():
    """All records as a Pandas DataFrame.
    Columns: roll_no, name, subject_code, subject, date, status, marked_at"""
    import pandas as pd
    rows, _, _ = _run(
        """SELECT st.roll_no, st.name, sub.code AS subject_code, sub.name AS subject,
                  DATE(se.started_at) AS date, a.status, a.marked_at
           FROM attendance a
           JOIN students st  ON st.student_id = a.student_id
           JOIN sessions se  ON se.session_id = a.session_id
           JOIN subjects sub ON sub.subject_id = se.subject_id
           ORDER BY date, st.roll_no""", fetch="all")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    init_db()
    print("Connected to MySQL and tables are ready.")
