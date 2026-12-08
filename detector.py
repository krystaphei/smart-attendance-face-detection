"""Haar cascade classifier (Topic c): detects frontal faces in a grayscale image."""

import cv2


class FaceDetector:
  def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(60,60)):
    path =cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    self.cascade = cv2.CascadeClassifier(path)
    if self.cascade.empty():
      raise IOError(f"Could not load Haar cascade from {path}")
    self.scale_factor = scale_factor
    self.min_neighbors = min_neighbors
    self.min_size = min_size

  def detect(self, gray):
    """Return a list of face boxes as (x, y, w, h) tuples."""
    faces = self.cascade.detectMultiScale(
      gray,
      scaleFactor=self.scale_factor,
      minNeighbors=self.min_neighbors,
      minSize=self.min_size,
    )
    return [tuple(int(v) for v in f) for f in faces]