"""
event_sink.py - sends the face module's events to the backend WITHOUT slowing the camera.

Events go into a queue and a background thread sends them. If the server is unreachable
the event is kept and retried, so a Wi-Fi hiccup does not lose a student's attendance.
(Needed because the pipeline fires each student's event only once.)

Use it in stable_live.py - see the example at the bottom of this file.
"""
import queue
import threading
import time

from client import APIError


class EventSink:
    def __init__(self, api, session_id, retry_seconds=2.0):
        self.api = api
        self.session_id = session_id
        self.retry_seconds = retry_seconds
        self._queue = queue.Queue()
        self._giving_up = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def push(self, events):
        """Call every frame with the events list from pipeline.process(). Returns at once."""
        for event in events:
            self._queue.put(event)

    def _worker(self):
        while True:
            event = self._queue.get()
            if event is None:
                return
            while True:
                try:
                    result = self.api.send_recognition_event(self.session_id, event)
                    print(f"  backend: {event['student_id']} -> {result}")
                    break
                except APIError as error:
                    if error.status_code is None and not self._giving_up:
                        time.sleep(self.retry_seconds)      # server unreachable: try again
                        continue
                    print(f"  backend refused {event['student_id']}: {error}")
                    break

    def close(self, timeout=10):
        """Wait (up to timeout seconds) for waiting events to be sent. Call before ending the class."""
        self._queue.put(None)
        self._thread.join(timeout)
        self._giving_up = True


# ----------------------------------------------------------------------
# Example for stable_live.py (names from his README - check them against his code):
#
#   import os
#   from client import AttendanceClient
#   from event_sink import EventSink
#
#   api = AttendanceClient("http://127.0.0.1:5000/api")
#   api.login(os.environ["ATTENDANCE_USER"], os.environ["ATTENDANCE_PASSWORD"])
#   session_id = api.start_session(subject_id=1)
#   sink = EventSink(api, session_id)
#
#   while True:                                   # his existing loop
#       ...
#       views, events = pipeline.process(frame)
#       for event in events:
#           print("EVENT:", event)                # keep his print
#       sink.push(events)                         # <-- add this one line
#       ...
#
#   sink.close()                                  # when the loop ends (q pressed)
#   api.end_session(session_id)                   # marks everyone else absent
# ----------------------------------------------------------------------
