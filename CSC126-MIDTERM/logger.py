"""Writes attendance entries to a CSV file. Each person ID is logged once per run."""

import csv
import os
from datetime import datetime


class AttendanceLogger:
  def __init__(self, path="attendance_log.csv"):
    self.path =path
    self.logged = set()
    self.session = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
    self.file = open(path, "a", newline="")
    self.writer = csv.writer(self.file)
    if needs_header:
      self.writer.writerow(["session", "person_id", "time_detected"])
      self.file.flush()

  def log(self, person_id):
    """Log a person once. Returns True if this was a new entry."""
    if person_id in self.logged:
      return False
    self.logged.add(person_id)
    now = datetime.now().strftime("%H:%M:%S")
    self.writer.writerow([self.session, f"Person {person_id}", now])
    self.file.flush()
    return True
  
  def close(self):
    self.file.close()