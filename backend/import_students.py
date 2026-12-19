"""
import_students.py - load your real students from a CSV file into the system.

1. Make a file students.csv with the columns:  roll_no,name,email
   (export it from Excel: File > Save As > CSV)
2. Start the server (python app.py) in another terminal.
3. Run:  python import_students.py
It asks for your admin login. Students already in the system are skipped.
"""
import csv
import os
import sys
from getpass import getpass

from client import AttendanceClient, APIError

CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else "students.csv"
SERVER = os.getenv("ATTENDANCE_SERVER", "http://127.0.0.1:5000/api")

username = os.getenv("ATTENDANCE_USER") or input("Admin username: ")
password = os.getenv("ATTENDANCE_PASSWORD") or getpass("Admin password: ")

api = AttendanceClient(SERVER)
try:
    api.login(username, password)
except APIError as error:
    sys.exit(f"Login failed: {error}")

added, skipped = 0, 0
with open(CSV_FILE, newline="", encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        roll_no = row["roll_no"].strip()
        name = row["name"].strip()
        email = (row.get("email") or "").strip() or None
        if not roll_no or not name:
            continue
        try:
            api.add_student(roll_no, name, email)
            added += 1
            print("Added:  ", roll_no, name)
        except APIError as error:
            skipped += 1
            print("Skipped:", roll_no, name, "-", error)

print(f"\nDone. {added} added, {skipped} skipped.")
