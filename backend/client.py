"""
client.py - easy helper for talking to the attendance backend.
Teammates import this instead of writing requests code themselves.

Setup:   pip install requests numpy
Usage:
    from client import AttendanceClient

    api = AttendanceClient("http://127.0.0.1:5000/api")
    api.login("person1", "their_password")

    session_id = api.start_session(subject_id=1)
    api.mark_present(session_id, student_id=5)      # True the first time, False after
    api.end_session(session_id)
"""
import numpy as np
import requests


class APIError(Exception):
    """Raised when the server says something went wrong (wrong input, no permission...)."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class AttendanceClient:
    def __init__(self, base_url="http://127.0.0.1:5000/api", timeout=10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = None
        self._credentials = None      # remembered so we can log in again if the token expires

    # ------------------------------------------------------------
    # Internal: send a request and return the JSON answer
    # ------------------------------------------------------------
    def _request(self, method, path, retry=True, **kwargs):
        headers = {}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        try:
            response = requests.request(method, self.base_url + path, headers=headers,
                                        timeout=self.timeout, **kwargs)
        except requests.ConnectionError:
            raise APIError("Cannot reach the server. Is 'python app.py' running?")

        # token expired (8 hours)? log in again once and retry
        if response.status_code == 401 and retry and self._credentials and path != "/auth/login":
            self.login(*self._credentials)
            return self._request(method, path, retry=False, **kwargs)

        try:
            data = response.json()
        except ValueError:
            raise APIError("Server sent a strange answer", response.status_code)
        if response.status_code >= 400:
            raise APIError(data.get("error", "Request failed"), response.status_code)
        return data

    # ------------------------------------------------------------
    # Login
    # ------------------------------------------------------------
    def health(self):
        return self._request("GET", "/health")["status"] == "ok"

    def login(self, username, password):
        data = self._request("POST", "/auth/login", json={"username": username, "password": password})
        self.token = data["token"]
        self._credentials = (username, password)
        return data["role"]

    def register(self, username, password, role="teacher"):
        """First ever user becomes admin. After that you must be logged in as admin."""
        return self._request("POST", "/auth/register",
                             json={"username": username, "password": password, "role": role})

    # ------------------------------------------------------------
    # Students and faces
    # ------------------------------------------------------------
    def students(self):
        return self._request("GET", "/students")

    def add_student(self, roll_no, name, email=None):
        return self._request("POST", "/students",
                             json={"roll_no": roll_no, "name": name, "email": email})["student_id"]

    def remove_student(self, student_id):
        return self._request("DELETE", f"/students/{student_id}")["removed"]

    def save_embedding(self, student_id, embedding):
        """embedding can be a numpy array or a list of numbers."""
        values = np.asarray(embedding, dtype=float).tolist()
        return self._request("PUT", f"/students/{student_id}/embedding",
                             json={"embedding": values})["saved"]

    def get_embeddings(self):
        """Returns [(student_id, name, numpy_array), ...]. Load this once when recognition starts."""
        rows = self._request("GET", "/embeddings")
        return [(r["student_id"], r["name"], np.array(r["embedding"], dtype=np.float32))
                for r in rows]

    # ------------------------------------------------------------
    # Subjects
    # ------------------------------------------------------------
    def subjects(self):
        return self._request("GET", "/subjects")

    def add_subject(self, code, name):
        return self._request("POST", "/subjects", json={"code": code, "name": name})["subject_id"]

    # ------------------------------------------------------------
    # Classes (sessions) and marking
    # ------------------------------------------------------------
    def start_session(self, subject_id):
        return self._request("POST", "/sessions", json={"subject_id": subject_id})["session_id"]

    def end_session(self, session_id):
        """Closes the class. Returns {'marked_absent': n, 'notifications_created': {...}}"""
        return self._request("POST", f"/sessions/{session_id}/end")

    def mark_present(self, session_id, student_id):
        """True = newly marked. False = already marked / class closed (not an error)."""
        data = self._request("POST", "/attendance/mark",
                             json={"session_id": session_id, "student_id": student_id})
        return data["marked"]

    def send_recognition_event(self, session_id, event):
        """Send one event from the face module (the dict it prints as EVENT: {...}).
        Returns {'marked': True/False, 'reason': ...}. event['student_id'] is the roll number."""
        payload = dict(event)
        payload["session_id"] = session_id
        return self._request("POST", "/attendance/event", json=payload)

    def override(self, session_id, student_id, status):
        """Teacher correction. status = 'present' or 'absent'."""
        return self._request("PUT", "/attendance/override",
                             json={"session_id": session_id, "student_id": student_id,
                                   "status": status})["updated"]

    def session_attendance(self, session_id):
        return self._request("GET", f"/sessions/{session_id}/attendance")

    # ------------------------------------------------------------
    # Reports (for the dashboard)
    # ------------------------------------------------------------
    def report(self, subject_id=None):
        """Every student's total / present / percentage."""
        params = {"subject_id": subject_id} if subject_id else None
        return self._request("GET", "/analytics/report", params=params)

    def student_report(self, student_id, subject_id=None):
        params = {"subject_id": subject_id} if subject_id else None
        return self._request("GET", f"/analytics/students/{student_id}", params=params)

    def defaulters(self, threshold=None, subject_id=None):
        params = {}
        if threshold is not None:
            params["threshold"] = threshold
        if subject_id:
            params["subject_id"] = subject_id
        return self._request("GET", "/analytics/defaulters", params=params)["students"]

    def report_dataframe(self, subject_id=None):
        """Same as report() but as a Pandas table (needs: pip install pandas)."""
        import pandas as pd
        return pd.DataFrame(self.report(subject_id))

    # ------------------------------------------------------------
    # Notifications
    # ------------------------------------------------------------
    def notifications(self, unread_only=False, student_id=None):
        params = {}
        if unread_only:
            params["unread"] = 1
        if student_id:
            params["student_id"] = student_id
        return self._request("GET", "/notifications", params=params)

    def mark_notification_read(self, notification_id):
        return self._request("PUT", f"/notifications/{notification_id}/read")["read"]


# ------------------------------------------------------------------
# Quick self-test:  python client.py <username> <password>
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python client.py <username> <password>")
        sys.exit(1)
    api = AttendanceClient()
    print("Server alive:", api.health())
    print("Logged in as:", api.login(sys.argv[1], sys.argv[2]))
    print("Students:", len(api.students()))
    print("Subjects:", len(api.subjects()))
    for row in api.report():
        print(f"  {row['roll_no']:>6}  {row['name']:<15} {row['present']}/{row['total']}  {row['percentage']}%")
