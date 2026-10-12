import numpy as np

class CentroidTracker:
  def __init__(self, max_disappeared=15, max_distance=80):
    self.next_id = 1
    self.centroids = {}
    self.boxes = {}
    self.disappeared = {}
    self.max_disappeared = max_disappeared
    self.max_distance = max_distance

  def _register(self, centroid, box):
    self.centroids[self.next_id] = centroid
    self.boxes[self.next_id] = box
    self.disappeared[self.next_id] = 0
    self.next_id += 1

  def _deregister(self, obj_id):
    del self.centroids[obj_id]
    del self.boxes[obj_id]
    del self.disappeared[obj_id]

  def _mark_missing(self, obj_id):
    self.disappeared[obj_id] += 1
    if self.disappeared[obj_id] > self.max_disappeared:
      self._deregister(obj_id)

  def update(self, boxes):
    """Take this frame's face boxes and return {id: (centroid, box)} for every face visible in this frame."""

    if len(boxes) == 0:
      for obj_id in list(self.disappeared):
        self._mark_missing(obj_id)
      return {}

    new_centroids = [(x + w // 2, y + h // 2) for x, y, w, h in boxes]

    if len(self.centroids) == 0:
      for c,b in zip(new_centroids, boxes):
        self._register(c, b)
      return {i: (self.centroids[i], self.boxes[i]) for i in self.centroids}

    ids = list(self.centroids.keys())
    old = np.array([self.centroids[i] for i in ids], dtype=float)
    new = np.array(new_centroids, dtype=float)

    dist = np.linalg.norm(old[:, None, :] - new[None, :, :], axis=2)

    rows = dist.min(axis=1).argsort()
    cols = dist.argmin(axis=1)[rows]

    used_rows, used_cols = set(), set()
    visible = {}
    for r, c in zip(rows, cols):
      if r in used_rows or c in used_cols:
        continue
      obj_id = ids[r]
      self.centroids[obj_id] = new_centroids[c]
      self.boxes[obj_id] = boxes[c]
      self.disappeared[obj_id] = 0
      visible[obj_id] = (new_centroids[c], boxes[c])
      used_rows.add(r)
      used_cols.add(c)

    for r in set(range(len(ids))) - used_rows:
      self._mark_missing(ids[r])

    for c in set(range(len(boxes))) - used_cols:
      self._register(new_centroids[c], boxes[c])
      new_id = self.next_id - 1
      visible[new_id] = (new_centroids[c], boxes[c])

    return visible