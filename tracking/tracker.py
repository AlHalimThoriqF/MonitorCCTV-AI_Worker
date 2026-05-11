import time

import numpy as np


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1)


class Track:
    def __init__(self, track_id, bbox):
        self.track_id = track_id
        self.bbox = np.array(bbox, dtype=np.float32)
        self.prev_bbox = self.bbox.copy()
        self.velocity = np.zeros(4, dtype=np.float32)
        self.missed = 0
        self.hits = 1
        self.identity_id = None
        self.identity_name = None
        self.identity_score = 0.0
        self.last_recognized_at = 0.0
        self.updated_at = time.time()

    def predict(self):
        if self.missed:
            self.bbox = self.bbox + self.velocity
        return self.bbox

    def update(self, bbox, smooth=0.65):
        bbox = np.array(bbox, dtype=np.float32)
        self.prev_bbox = self.bbox.copy()
        self.bbox = (self.bbox * smooth) + (bbox * (1.0 - smooth))
        self.velocity = self.bbox - self.prev_bbox
        self.missed = 0
        self.hits += 1
        self.updated_at = time.time()

    def mark_missed(self):
        self.missed += 1
        self.predict()

    def to_result(self):
        return {
            "track_id": self.track_id,
            "bbox": self.bbox.astype(int).tolist(),
            "user_id": self.identity_id,
            "full_name": self.identity_name,
            "confidence": float(self.identity_score),
            "missed": self.missed,
        }


class FaceTracker:
    """Small SORT-like IoU tracker tuned for CPU-only face CCTV streams."""

    def __init__(self, max_missed=8, iou_threshold=0.25, smooth=0.65):
        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self.smooth = smooth
        self.next_id = 1
        self.tracks = []

    def update(self, detections):
        boxes = [det["bbox"] for det in detections]
        for track in self.tracks:
            track.predict()

        unmatched_tracks = set(range(len(self.tracks)))
        unmatched_dets = set(range(len(boxes)))
        matches = []

        if self.tracks and boxes:
            scores = []
            for ti, track in enumerate(self.tracks):
                for di, box in enumerate(boxes):
                    scores.append((iou(track.bbox, box), ti, di))

            for score, ti, di in sorted(scores, reverse=True):
                if score < self.iou_threshold:
                    break
                if ti not in unmatched_tracks or di not in unmatched_dets:
                    continue
                matches.append((ti, di))
                unmatched_tracks.remove(ti)
                unmatched_dets.remove(di)

        for ti, di in matches:
            self.tracks[ti].update(boxes[di], smooth=self.smooth)
            detections[di]["track"] = self.tracks[ti]

        for ti in unmatched_tracks:
            self.tracks[ti].mark_missed()

        for di in unmatched_dets:
            track = Track(self.next_id, boxes[di])
            self.next_id += 1
            self.tracks.append(track)
            detections[di]["track"] = track

        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]
        return [track.to_result() for track in self.tracks]
