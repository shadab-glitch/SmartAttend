"""
Tests the whole API.  Run:  python test_api.py
WARNING: this EMPTIES all tables. Point DB_NAME in .env at a separate TEST database.
"""
import attendance_db as db
import extra_db as xdb
from app import create_app
import app as appmod

app = create_app()
for t in ("notifications", "attendance", "sessions", "subjects", "students", "users"):
    db._run(f"DELETE FROM {t}")

c = app.test_client()
ok = lambda cond, label: print(("PASS  " if cond else "FAIL  ") + label) or (cond or exit(1))

# --- authentication ---
r = c.get("/api/students");                                   ok(r.status_code == 401, "no token -> 401")
r = c.post("/api/auth/register", json={"username": "admin", "password": "short"})
ok(r.status_code == 400, "weak password rejected")
r = c.post("/api/auth/register", json={"username": "admin", "password": "Admin#12345"})
ok(r.status_code == 201 and r.json["role"] == "admin", "first user becomes admin")
r = c.post("/api/auth/register", json={"username": "hacker", "password": "Hacker#12345"})
ok(r.status_code == 403, "anonymous cannot create more users")
r = c.post("/api/auth/login", json={"username": "admin", "password": "wrongpass"})
ok(r.status_code == 401, "wrong password -> 401")
r = c.post("/api/auth/login", json={"username": "admin", "password": "Admin#12345"})
H = {"Authorization": "Bearer " + r.json["token"]}
ok(r.status_code == 200, "login works")
r = c.post("/api/auth/register", headers=H, json={"username": "teacher1", "password": "Teach#12345"})
ok(r.status_code == 201 and r.json["role"] == "teacher", "admin creates teacher")
T = {"Authorization": "Bearer " + c.post("/api/auth/login", json={"username": "teacher1", "password": "Teach#12345"}).json["token"]}
r = c.post("/api/students", headers=T, json={"roll_no": "1", "name": "X"})
ok(r.status_code == 403, "teacher cannot add students (role check)")

# --- setup data ---
ids = {}
for roll, name in [("101", "Aarav"), ("102", "Sara"), ("103", "Imran")]:
    r = c.post("/api/students", headers=H, json={"roll_no": roll, "name": name, "email": name.lower() + "@test.com"})
    ids[name] = r.json["student_id"]
ok(len(ids) == 3, "3 students added")
r = c.post("/api/students", headers=H, json={"roll_no": "101", "name": "Dup"})
ok(r.status_code == 400, "duplicate roll number rejected")
r = c.put(f"/api/students/{ids['Aarav']}/embedding", headers=H, json={"embedding": [0.1] * 128})
ok(r.status_code == 200, "embedding saved")
r = c.get("/api/embeddings", headers=T)
ok(len(r.json) == 1 and len(r.json[0]["embedding"]) == 128, "embeddings returned")
subj = c.post("/api/subjects", headers=H, json={"code": "MA101", "name": "Mathematics"}).json["subject_id"]

# --- run 4 classes: Imran always absent, Sara absent in class 1 only ---
def run_class(present):
    sid = c.post("/api/sessions", headers=T, json={"subject_id": subj}).json["session_id"]
    for name in present:
        c.post("/api/attendance/mark", headers=T, json={"session_id": sid, "student_id": ids[name]})
    return sid, c.post(f"/api/sessions/{sid}/end", headers=T)

s1, r1 = run_class(["Aarav"])
for _ in range(3):
    run_class(["Aarav", "Sara"])
ok(r1.json["marked_absent"] == 2, "end session marks 2 absent")

# --- duplicate prevention ---
sid = c.post("/api/sessions", headers=T, json={"subject_id": subj}).json["session_id"]
r1 = c.post("/api/attendance/mark", headers=T, json={"session_id": sid, "student_id": ids["Aarav"]})
r2 = c.post("/api/attendance/mark", headers=T, json={"session_id": sid, "student_id": ids["Aarav"]})
ok(r1.status_code == 201 and r2.status_code == 200 and r2.json["marked"] is False, "duplicate mark blocked")
r = c.post(f"/api/sessions/{sid}/end", headers=T)
r = c.post(f"/api/sessions/{sid}/end", headers=T)
ok(r.status_code == 409, "cannot end a session twice")
r = c.post("/api/attendance/mark", headers=T, json={"session_id": sid, "student_id": ids["Sara"]})
ok(r.json["marked"] is False, "cannot mark after session closed")

# --- calculations (5 closed sessions: Aarav 5/5, Sara 3/5, Imran 0/5) ---
rep = {x["name"]: x for x in c.get("/api/analytics/report", headers=T).json}
ok(rep["Aarav"]["percentage"] == 100.0, "Aarav 100%")
ok(rep["Sara"]["percentage"] == 60.0 and rep["Sara"]["total"] == 5, "Sara 60% (3 of 5)")
ok(rep["Imran"]["percentage"] == 0.0, "Imran 0%")
r = c.get("/api/analytics/defaulters?threshold=75", headers=T)
ok({s["name"] for s in r.json["students"]} == {"Sara", "Imran"}, "defaulters = Sara, Imran")
r = c.get(f"/api/analytics/students/{ids['Sara']}?subject_id={subj}", headers=T)
ok(r.json["present"] == 3, "single student summary")

# --- manual override ---
r = c.put("/api/attendance/override", headers=T, json={"session_id": s1, "student_id": ids["Sara"], "status": "present"})
rep = {x["name"]: x for x in c.get("/api/analytics/report", headers=T).json}
ok(r.status_code == 200 and rep["Sara"]["percentage"] == 80.0, "override changes Sara to 80%")

# --- notifications ---
notes = c.get("/api/notifications", headers=T).json
kinds = [(n["name"], n["kind"]) for n in notes]
ok(("Imran", "low_attendance") in kinds and ("Imran", "absent") in kinds, "Imran got absent + low_attendance")
ok(len(notes) == len({(n["student_id"], n["session_id"], n["kind"]) for n in notes}), "no duplicate notifications")
print("   sample:", notes[0]["message"])
r = c.put(f"/api/notifications/{notes[0]['id']}/read", headers=T)
ok(r.status_code == 200 and len(c.get("/api/notifications?unread=1", headers=T).json) == len(notes) - 1, "mark notification read")

# --- removing a student keeps history ---
c.delete(f"/api/students/{ids['Imran']}", headers=H)
ok(len(c.get("/api/students", headers=T).json) == 2, "removed student hidden from list")
# --- events from the face recognition module (ai_module) ---
r = c.post("/api/students", headers=H, json={"roll_no": "21/CS/045", "name": "Bad"})
ok(r.status_code == 400, "roll number with / rejected (must match the face module's ids)")
riya = c.post("/api/students", headers=H, json={"roll_no": "ST101", "name": "Riya"}).json["student_id"]
c.put(f"/api/students/{riya}/embedding", headers=H, json={"embedding": [0.1] * 512})
ev_session = c.post("/api/sessions", headers=T, json={"subject_id": subj}).json["session_id"]
event = {"session_id": ev_session, "student_id": "ST101", "similarity": 0.7123,
         "status": "recognized", "source": "face_recognition", "timestamp": "2026-12-16T10:30:00"}
post = lambda body: c.post("/api/attendance/event", headers=T, json=body)

r = post(event)
ok(r.status_code == 201 and r.json["marked"] and r.json["student"] == "Riya", "recognition event marks student present")
r = post(event)
ok(r.status_code == 200 and r.json["marked"] is False and "Already" in r.json["reason"], "same event again -> no duplicate")
r = post({**event, "status": "unknown"})
ok(r.json["marked"] is False and "only 'recognized'" in r.json["reason"], "non-recognized status ignored")
r = post({**event, "student_id": "ST999"})
ok(r.json["marked"] is False and "No active student" in r.json["reason"], "unknown roll number ignored")
ok(post({**event, "session_id": 999999}).status_code == 404, "unknown session -> 404")
ok(post({**event, "similarity": "high"}).status_code == 400, "non-numeric similarity -> 400")
row = c.get(f"/api/sessions/{ev_session}/attendance", headers=T).json[0]
ok(abs(row["similarity"] - 0.7123) < 1e-4 and row["source"] == "face_recognition", "similarity and source saved")

ev_session2 = c.post("/api/sessions", headers=T, json={"subject_id": subj}).json["session_id"]
appmod.MIN_EVENT_SIMILARITY = 0.9
r = c.post("/api/attendance/event", headers=T, json={**event, "session_id": ev_session2, "similarity": 0.7})
ok(r.json["marked"] is False and "below the minimum" in r.json["reason"], "minimum similarity enforced")
appmod.MIN_EVENT_SIMILARITY = 0.0
c.post(f"/api/sessions/{ev_session2}/end", headers=T)
r = c.post("/api/attendance/event", headers=T, json={**event, "session_id": ev_session2})
ok(r.json["marked"] is False and "closed" in r.json["reason"], "event for a closed session ignored")

c.delete(f"/api/students/{riya}", headers=H)
row, _, _ = db._run("SELECT embedding FROM students WHERE student_id = %s", (riya,), fetch="one")
ok(row["embedding"] is None, "removing a student also deletes their stored face data")
r = post({**event, "session_id": ev_session})
ok(r.json["marked"] is False and "No active student" in r.json["reason"], "removed student can no longer be marked")

print("\nALL API TESTS PASSED")
