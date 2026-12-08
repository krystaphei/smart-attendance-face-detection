import argparse
import os
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2

from detector import FaceDetector
from logger import AttendanceLogger
from preprocess import resize_frame, to_gray_equalized
from tracker import CentroidTracker

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
GREEN = (0, 200, 0)
YELLOW = (0, 215, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def parse_args():
  p = argparse.ArgumentParser(description="Smart attendance with face detection")
  p.add_argument("--source", default="0", help="webcam index, video path, or image path")
  p.add_argument("--width", type=int, default=640, help="frame width used for processing")
  p.add_argument("--confirm", type=int, default=5, help="frames a face must be tracked before it is logged")
  p.add_argument("--log", default="attendance_log.csv", help="CSV output file")
  return p.parse_args()


def process_frame(frame, detector, tracker, seen, trails, logger, confirm, width):
  """Run the full pipeline on one frame and return the resized frame plus the tracked faces visible in it."""
  frame = resize_frame(frame, width)
  gray = to_gray_equalized(frame)
  faces = detector.detect(gray)
  tracked = tracker.update(faces)

  for obj_id, (centroid, _box) in tracked.items():
    seen[obj_id] += 1
    trails[obj_id].append(centroid)
    if seen[obj_id] >= confirm:
      logger.log(obj_id)
  return frame, tracked

def draw_results(frame, tracked, seen, trails, confirm, present, fps=None):
  """Draw boxes, ID labels, motion trails, and the live counter."""
  for obj_id, (_centroid, (x, y, w, h)) in tracked.items():
    confirmed = seen[obj_id] >= confirm
    color = GREEN if confirmed else YELLOW
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = f"Person {obj_id}" if confirmed else "Detecting..."
    cv2.putText(frame, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    pts = list(trails[obj_id])
    for i in range(1, len(pts)):
      cv2.line(frame, pts[i - 1], pts[i], color, 2)

  cv2.rectangle(frame, (0, 0), (230, 62 if fps is not None else 38), BLACK, -1)
  cv2.putText(frame, f"Present: {present}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
  if fps is not None:
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
  return frame


def save_screenshot(frame):
  os.makedirs("screenshots", exist_ok=True)
  name = datetime.now().strftime("screenshots/capture_%Y%m%d_%H%M%S.png")
  cv2.imwrite(name, frame)
  print(f"Saved {name}")


def main():
  args = parse_args()
  detector = FaceDetector()
  logger = AttendanceLogger(args.log)
  seen = defaultdict(int)
  trails = defaultdict(lambda: deque(maxlen=30))

  if args.source.lower().endswith(IMAGE_EXTS):
    image = cv2.imread(args.source)
    if image is None:
      raise SystemExit(f"Could not read image: {args.source}")
    tracker = CentroidTracker()
    frame, tracked = process_frame(image, detector, tracker, seen, trails, logger, 1, args.width)
    frame = draw_results(frame, tracked, seen, trails, 1, len(logger.logged))
    os.makedirs("screenshots", exist_ok=True)
    out = "screenshots/result_" + os.path.basename(args.source)
    cv2.imwrite(out, frame)
    print(f"Faces found: {len(tracked)}. Saved {out}")
    cv2.imshow("Smart Attendance", frame)
    cv2.waitKey(0)
    logger.close()
    cv2.destroyAllWindows()
    return

  source = int(args.source) if args.source.isdigit() else args.source
  cap = cv2.VideoCapture(source)
  if not cap.isOpened():
    raise SystemExit(f"Could not open source: {args.source}")

  tracker = CentroidTracker()
  prev_time = time.time()

  while True:
    ok, frame = cap.read()
    if not ok:
      break

    frame, tracked = process_frame(frame, detector, tracker, seen, trails, logger, args.confirm, args.width)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now

    frame = draw_results(frame, tracked, seen, trails, args.confirm, len(logger.logged), fps)
    cv2.imshow("Smart Attendance", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
      break
    if key == ord("s"):
      save_screenshot(frame)

  cap.release()
  logger.close()
  cv2.destroyAllWindows()
  print(f"Done. People logged this session: {len(logger.logged)}")


if __name__ == "__main__":
  main()