"""Image operations (Topic a): resizing, grayscale conversion, blur, and histogram equalization. These steps prepare each frame for the Haar cascade."""

import cv2

def resize_frame(frame, width=640):
  """Shrink a frame to the given width while keeping the aspect ratio. Smaller frames make detection faster."""
  h, w = frame.shape[:2]
  if w <= width:
    return frame
  scale = width / w
  return cv2.resize(frame, (width, int(h *scale)), interpolation=cv2.INTER_AREA)

def to_gray_equalized(frame):
  """Convert to grayscale, lightly blur to reduce noise, then equalize the histogram so faces are easier to detect in dim ir uneven lighting."""
  gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  gray = cv2.GaussianBlur(gray, (3, 3), 0)
  return cv2.equalizeHist(gray)