"""
notifications.py - creates notifications after a session ends.
Rules:  1) every absent student gets an 'absent' notification
        2) if their subject attendance is below the threshold, they also get 'low_attendance'
Optionally emails the student if SMTP settings are filled in .env
"""
import os
import smtplib
from email.message import EmailMessage

import extra_db as xdb


def _send_email(to_addr, subject, body):
    host = os.getenv("SMTP_HOST")
    if not (host and to_addr):
        return False                      # email not configured, DB notification is enough
    try:
        msg = EmailMessage()
        msg["From"] = os.getenv("SMTP_USER", "")
        msg["To"] = to_addr
        msg["Subject"] = subject
        msg.set_content(body)
        with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587")), timeout=10) as s:
            s.starttls()
            s.login(os.getenv("SMTP_USER", ""), os.getenv("SMTP_PASSWORD", ""))
            s.send_message(msg)
        return True
    except Exception as exc:              # never let email failure break attendance
        print("Email failed:", exc)
        return False


def generate_for_session(session_id, threshold):
    """Returns {'absent': n, 'low_attendance': n} (only newly created ones)."""
    session = xdb.get_session(session_id)
    counts = {"absent": 0, "low_attendance": 0}
    date_text = session["started_at"].strftime("%d %b %Y")

    for stu in xdb.session_absentees(session_id):
        msg = f"{stu['name']} was absent for {session['subject_name']} on {date_text}."
        if xdb.create_notification(stu["student_id"], session_id, "absent", msg):
            counts["absent"] += 1
            _send_email(stu["email"], "Absence notice", msg)

        summary = xdb.student_summary(stu["student_id"], session["subject_id"])
        if summary and summary["percentage"] is not None and summary["percentage"] < threshold:
            msg = (f"{stu['name']}'s attendance in {session['subject_name']} is "
                   f"{summary['percentage']}%, below the required {threshold:g}%.")
            if xdb.create_notification(stu["student_id"], session_id, "low_attendance", msg):
                counts["low_attendance"] += 1
                _send_email(stu["email"], "Low attendance warning", msg)
    return counts
