"""визуальная одометрия: сопоставление точек, геометрия двух кадров, накопление траектории"""
import cv2
import numpy as np


def hamming_distance_matrix(desc1, desc2):
    """матрица расстояний Хэмминга между двумя наборами дескрипторов"""
    desc1 = np.ascontiguousarray(desc1, dtype=np.uint8)
    desc2 = np.ascontiguousarray(desc2, dtype=np.uint8)
    if desc1.shape[1] % 8 != 0 or desc1.shape[1] != desc2.shape[1]:
        raise ValueError("Длина дескрипторов должна совпадать и быть кратна 8 байтам")
    # дескриптор (32 байта) рассматривается как 4 числа по 64 бита
    words1 = desc1.view(np.uint64)
    words2 = desc2.view(np.uint64)
    distances = np.zeros((len(desc1), len(desc2)), dtype=np.uint16)
    # XOR оставляет единицы там, где биты различаются, bitwise_count считает их число
    for k in range(words1.shape[1]):
        distances += np.bitwise_count(words1[:, k, None] ^ words2[None, :, k]).astype(np.uint16)
    return distances


def match_descriptors(desc1, desc2, ratio=0.8, cross_check=True):
    """сопоставляет дескрипторы: тест отношения и взаимная проверка"""
    empty = np.zeros(0, dtype=np.int64)
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) < 2:
        return empty, empty

    # расстояния между всеми парами дескрипторов
    distances = hamming_distance_matrix(desc1, desc2)
    rows = np.arange(len(desc1))
    # для каждой точки первого кадра - ближайшая точка второго
    best = np.argmin(distances, axis=1)
    # тест отношения: лучший кандидат должен быть заметно ближе второго
    two_smallest = np.partition(distances, 1, axis=1)[:, :2].astype(np.float64)
    keep = two_smallest[:, 0] < ratio * two_smallest[:, 1]
    if cross_check:
        # взаимная проверка: пара должна быть лучшей и в обратную сторону
        reverse_best = np.argmin(distances, axis=0)
        keep &= reverse_best[best] == rows
    return rows[keep], best[keep]


# поиск соответствий точек между двумя соседними кадрами

_EMPTY = np.zeros((0, 2), dtype=np.float32)


class OrbFrontend:
    name = "orb"

    def __init__(self, n_features=2000, ratio=0.8, matcher="own"):
        if matcher not in ("own", "opencv"):
            raise ValueError("matcher: 'own' или 'opencv'")
        # детектор особых точек ORB
        self.orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
        self.ratio = ratio
        self.matcher = matcher
        self._cached_image = None
        self._cached_features = None

    def _features(self, gray, mask):
        # особые точки и их дескрипторы
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
        return points, descriptors

    def track(self, prev_gray, cur_gray, mask=None, cur_mask=None):
        # признаки предыдущего кадра уже посчитаны на прошлом шаге
        if self._cached_image is prev_gray:
            pts1, desc1 = self._cached_features
        else:
            pts1, desc1 = self._features(prev_gray, mask)
        # точки текущего кадра
        pts2, desc2 = self._features(cur_gray, cur_mask)
        self._cached_image, self._cached_features = cur_gray, (pts2, desc2)

        if desc1 is None or desc2 is None or len(pts1) < 2 or len(pts2) < 2:
            return _EMPTY, _EMPTY
        # сопоставление дескрипторов: собственное или библиотечное
        if self.matcher == "own":
            idx1, idx2 = match_descriptors(desc1, desc2, self.ratio, cross_check=True)
        else:
            idx1, idx2 = _match_opencv(desc1, desc2, self.ratio)
        return pts1[idx1], pts2[idx2]


def _match_opencv(desc1, desc2, ratio):
    """библиотечное сопоставление (для сравнения с собственным)."""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(desc1, desc2, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(desc2, desc1)}
    idx1, idx2 = [], []
    for pair in forward:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < ratio * second.distance and reverse.get(first.trainIdx) == first.queryIdx:
            idx1.append(first.queryIdx)
            idx2.append(first.trainIdx)
    return np.array(idx1, dtype=np.int64), np.array(idx2, dtype=np.int64)


class KltFrontend:
    name = "klt"

    def __init__(self, n_features=2000, min_distance=8, window=21, levels=3, max_backward_error=1.0):
        self.n_features = n_features
        self.min_distance = min_distance
        self.max_backward_error = max_backward_error
        self.lk_params = dict(
            winSize=(window, window),
            maxLevel=levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def track(self, prev_gray, cur_gray, mask=None, cur_mask=None):
        # углы на прошлом кадре (детектор Ши - Томаси)
        corners = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=self.n_features, qualityLevel=0.01, minDistance=self.min_distance, mask=mask
        )
        if corners is None or len(corners) < 8:
            return _EMPTY, _EMPTY
        # каждый угол сместился на текущем кадре (метод Лукаса-Канаде)
        forward, status_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, corners, None, **self.lk_params)
        # обратное прослеживание: точка должна вернуться на своё место
        backward, status_b, _ = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, forward, None, **self.lk_params)
        error = np.linalg.norm((corners - backward).reshape(-1, 2), axis=1)

        pts1 = corners.reshape(-1, 2)
        pts2 = forward.reshape(-1, 2)
        height, width = cur_gray.shape[:2]
        # оставляем точки, которые прослежены в обе стороны и не вышли за кадр
        keep = (
            (status_f.ravel() == 1)
            & (status_b.ravel() == 1)
            & (error < self.max_backward_error)
            & (pts2[:, 0] >= 0)
            & (pts2[:, 0] < width)
            & (pts2[:, 1] >= 0)
            & (pts2[:, 1] < height)
        )
        # точки, попавшие под маску на текущем кадре, отбрасываются
        if cur_mask is not None and keep.any():
            cols = np.clip(pts2[:, 0].astype(int), 0, width - 1)
            rows = np.clip(pts2[:, 1].astype(int), 0, height - 1)
            keep &= cur_mask[rows, cols] > 0
        return pts1[keep], pts2[keep]


def make_frontend(name, n_features=2000, matcher="own"):
    """создаёт фронтенд по имени: 'orb' или 'klt'."""
    if name == "orb":
        return OrbFrontend(n_features=n_features, matcher=matcher)
    if name == "klt":
        return KltFrontend(n_features=n_features)
    raise ValueError(f"Неизвестный фронтенд: {name!r} (доступны 'orb' и 'klt')")
