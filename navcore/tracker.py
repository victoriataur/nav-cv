"""трекер объектов: фильтр Калмана для рамки и сопоставление по IoU"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from navcore.metrics import iou_matrix


class BoxKalman:
    """фильтр Калмана для рамки, cостояние: cx, cy, w, h, vx, vy"""

    def __init__(self, box):
        x1, y1, x2, y2 = box
        # состояние: центр рамки, её размер и скорость центра
        self.x = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.0, 0.0])
        # скорость вначале неизвестна, поэтому неуверенность в ней большая
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0])
        # модель движения: центр сдвигается на скорость, размер не меняется
        self.F = np.eye(6)
        self.F[0, 4] = self.F[1, 5] = 1.0
        # измеряются только cx, cy, w, h
        self.H = np.eye(4, 6)
        # шум модели движения и шум измерения рамки
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.5, 0.5])
        self.R = np.diag([4.0, 4.0, 9.0, 9.0])

    def predict(self):
        # прогноз: центр сдвигается на скорость
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, box):
        x1, y1, x2, y2 = box
        # измерение: новая рамка от детектора
        z = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        # коэффициент усиления Калмана
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # исправление прогноза по измерению
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


class Track:
    def __init__(self, track_id, box, label, score):
        self.id = track_id
        self.kalman = BoxKalman(box)
        self.label = label
        self.score = score
        self.hits = 1             # сколько раз объект найден
        self.misses = 0           # сколько кадров подряд не найден

    def box(self):
        return self.kalman.box()


class Tracker:
    def __init__(self, iou_threshold=0.3, max_misses=5, min_hits=2, high_score=0.5, low_score=0.1):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.high_score = high_score
        self.low_score = low_score
        self.tracks = []
        self.next_id = 1

    def match(self, tracks, boxes):
        """сопоставление треков и рамок венгерским алгоритмом по IoU"""
        # нечего сопоставлять
        if len(tracks) == 0 or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        # насколько каждая рамка трека перекрывается с каждой новой рамкой
        iou = iou_matrix([t.box() for t in tracks], boxes)
        # венгерский алгоритм: пары с наибольшим суммарным перекрытием
        rows, cols = linear_sum_assignment(-iou)
        # пары со слишком малым перекрытием отбрасываются
        pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= self.iou_threshold]
        used_tracks = {r for r, _ in pairs}
        used_boxes = {c for _, c in pairs}
        free_tracks = [i for i in range(len(tracks)) if i not in used_tracks]
        free_boxes = [i for i in range(len(boxes)) if i not in used_boxes]
        return pairs, free_tracks, free_boxes

    def update(self, detections):
        """обновляет треки по детекциям кадра, возвращает подтверждённые треки"""
        boxes, scores, labels = detections["boxes"], detections["scores"], detections["labels"]
        # детекции делятся на уверенные и слабые
        high = [i for i, s in enumerate(scores) if s >= self.high_score]
        low = [i for i, s in enumerate(scores) if self.low_score <= s < self.high_score]

        # прогноз положения всех треков
        for track in self.tracks:
            track.kalman.predict()

        # сначала сопоставляются уверенные детекции
        pairs, free_tracks, free_high = self.match(self.tracks, [boxes[i] for i in high])
        for t, d in pairs:
            self.apply(self.tracks[t], boxes[high[d]], scores[high[d]])

        # оставшиеся треки сопоставляются со слабыми детекциями (идея ByteTrack)
        rest = [self.tracks[i] for i in free_tracks]
        pairs, free_rest, _ = self.match(rest, [boxes[i] for i in low])
        for t, d in pairs:
            self.apply(rest[t], boxes[low[d]], scores[low[d]])
        for i in free_rest:
            rest[i].misses += 1

        # уверенные детекции без пары начинают новые треки
        for d in free_high:
            i = high[d]
            self.tracks.append(Track(self.next_id, boxes[i], labels[i], scores[i]))
            self.next_id += 1

        # давно потерянные треки удаляются
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return [t for t in self.tracks if t.hits >= self.min_hits and t.misses == 0]

    def apply(self, track, box, score):
        # трек найден на этом кадре: уточняем рамку и сбрасываем счётчик пропусков
        track.kalman.update(box)
        track.score = score
        track.hits += 1
        track.misses = 0
