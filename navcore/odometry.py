"""визуальная одометрия: сопоставление точек, геометрия двух кадров, накопление траектории"""

import cv2
import numpy as np


# собственная реализация сопоставления бинарных дескрипторов ORB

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
    # для каждой точки первого кадра — ближайшая точка второго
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
        # точки прошлого кадра уже найдены на предыдущем шаге, берём готовые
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
    """библиотечное сопоставление (для сравнения с собственным)"""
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
        # куда каждый угол сместился на текущем кадре (метод Лукаса-Канаде)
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
    """создаёт фронтенд по имени: 'orb' или 'klt'"""
    if name == "orb":
        return OrbFrontend(n_features=n_features, matcher=matcher)
    if name == "klt":
        return KltFrontend(n_features=n_features)
    raise ValueError(f"Неизвестный фронтенд: {name!r} (доступны 'orb' и 'klt')")


# оценка движения камеры по парам точек: 8-точечный алгоритм, RANSAC, метод Кабша

def normalize_points(points, K):
    """пиксели (N, 2) - нормированные координаты камеры (N, 2)"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    # вычитаем центр кадра и делим на фокусное расстояние
    x = (points[:, 0] - K[0, 2]) / K[0, 0]
    y = (points[:, 1] - K[1, 2]) / K[1, 1]
    return np.stack([x, y], axis=1)


def add_ones(points):
    """точки (N, 2) -> однородные координаты (N, 3): (x, y) -> (x, y, 1)"""
    return np.hstack([points, np.ones((len(points), 1))])


def hartley_transform(points):
    """матрица 3x3 для нормировки точек перед 8-точечным алгоритмом. После неё центр точек находится в нуле, а среднее расстояние до центра равно sqrt2. Без нормировки решение получается неточным"""
    center = points.mean(axis=0)
    mean_distance = np.mean(np.linalg.norm(points - center, axis=1))
    scale = np.sqrt(2.0) / max(mean_distance, 1e-12)
    return np.array([[scale, 0.0, -scale * center[0]], [0.0, scale, -scale * center[1]], [0.0, 0.0, 1.0]])


def equations_matrix(h1, h2):
    """матрица A системы уравнений для существенной матрицы E. Каждая пара точек даёт одно уравнение x2^T * E * x1 = 0"""
    rows = []
    for a, b in zip(h1, h2):
        rows.append([b[0] * a[0], b[0] * a[1], b[0] * a[2],
                     b[1] * a[0], b[1] * a[1], b[1] * a[2],
                     b[2] * a[0], b[2] * a[1], b[2] * a[2]])
    return np.array(rows)


def enforce_essential(E):
    """исправляет матрицу так, чтобы она была существенной: у существенной матрицы сингулярные числа равны (1, 1, 0)"""
    u, _, vt = np.linalg.svd(E)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def solve_essential(h1, h2, t1, t2):
    """существенная матрица по нормированным однородным точкам h1, h2"""
    A = equations_matrix(h1, h2)
    _, _, vt = np.linalg.svd(A)
    E = vt[-1].reshape(3, 3)
    # возвращаемся от нормированных координат к исходным
    E = t2.T @ E @ t1
    return enforce_essential(E)


def eight_point(x1, x2):
    """8-точечный алгоритм: существенная матрица по 8 и более парам точек. x1, x2 - нормированные координаты одних и тех же точек на двух кадрах"""
    if len(x1) < 8:
        raise ValueError("Для 8-точечного алгоритма нужно не менее 8 пар точек")
    # нормировка точек
    t1, t2 = hartley_transform(x1), hartley_transform(x2)
    h1 = add_ones(x1) @ t1.T
    h2 = add_ones(x2) @ t2.T
    # решение системы уравнений
    return solve_essential(h1, h2, t1, t2)


def sampson_distance(E, x1, x2):
    """насколько каждая пара точек не согласуется с матрицей E. Возвращает квадрат расстояния Сэмпсона для каждой пары, для идеальной пары он равен нулю"""
    h1, h2 = add_ones(x1), add_ones(x2)
    Ex1 = h1 @ E.T       # E * x1 для каждой точки
    Etx2 = h2 @ E        # E^T * x2 для каждой точки
    # числитель: (x2^T E x1)^2
    numerator = np.sum(h2 * Ex1, axis=1) ** 2
    denominator = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return numerator / np.maximum(denominator, 1e-18)


def estimate_essential_ransac(pts1, pts2, K, iterations=500, threshold_px=1.0, seed=0, refine_steps=2):
    """существенная матрица методом RANSAC (собственная реализация). Среди пар точек есть ошибочные. RANSAC много раз берёт 8 случайных пар, строит по ним матрицу E и считает, сколько всех пар с ней согласуется. Побеждает матрица с наибольшим числом согласованных пар. Возвращает (E, маска согласованных пар); при неудаче E = None"""
    # пиксели - нормированные координаты
    x1, x2 = normalize_points(pts1, K), normalize_points(pts2, K)
    n = len(x1)
    if n < 8:
        return None, np.zeros(n, dtype=bool)

    # порог ошибки: из пикселей в нормированные координаты
    threshold = (threshold_px / float(K[0, 0])) ** 2

    # нормировка всех точек
    t1, t2 = hartley_transform(x1), hartley_transform(x2)
    h1 = add_ones(x1) @ t1.T
    h2 = add_ones(x2) @ t2.T

    # случайные восьмёрки пар (seed делает результат повторяемым)
    rng = np.random.default_rng(seed)
    samples = np.argsort(rng.random((iterations, n)), axis=1)[:, :8]

    # перебор гипотез
    best_E, best_inliers, best_count = None, None, -1
    for sample in samples:
        # матрица по восьми парам
        E = solve_essential(h1[sample], h2[sample], t1, t2)
        # сколько пар с ней согласуется
        inliers = sampson_distance(E, x1, x2) < threshold
        count = inliers.sum()
        if count > best_count:
            best_E, best_inliers, best_count = E, inliers, count
    E, inliers = best_E, best_inliers

    # уточнение: пересчёт матрицы по всем согласованным парам
    for _ in range(refine_steps):
        if inliers.sum() < 8:
            break
        refined = eight_point(x1[inliers], x2[inliers])
        refined_inliers = sampson_distance(refined, x1, x2) < threshold
        # уточнение принимается, только если согласованных пар не стало меньше
        if refined_inliers.sum() < inliers.sum():
            break
        E, inliers = refined, refined_inliers

    if inliers.sum() < 8:
        return None, np.zeros(n, dtype=bool)
    return E, inliers


def estimate_essential_opencv(pts1, pts2, K, threshold_px=1.0):
    """существенная матрица средствами OpenCV (5-точечный алгоритм)"""
    n = len(pts1)
    if n < 8:
        return None, np.zeros(n, dtype=bool)
    E, mask = cv2.findEssentialMat(
        np.asarray(pts1, dtype=np.float64),
        np.asarray(pts2, dtype=np.float64),
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=threshold_px,
    )
    if E is None or E.shape != (3, 3):
        return None, np.zeros(n, dtype=bool)
    return E, mask.ravel().astype(bool)


def recover_relative_pose(E, pts1, pts2, K, inliers):
    """поворот R и направление сдвига t камеры по матрице E (cv2.recoverPose). У задачи четыре решения; выбирается то, при котором точки находятся перед обеими камерами. Возвращает R, t (длина t равна 1) и число точек, прошедших эту проверку"""
    p1 = np.asarray(pts1, dtype=np.float64)[inliers]
    p2 = np.asarray(pts2, dtype=np.float64)[inliers]
    count, R, t, _ = cv2.recoverPose(E, p1, p2, K)
    return R, t.ravel(), int(count)


def bearing_vectors(points, K):
    """пиксели (N, 2) -> единичные лучи из камеры к точкам (N, 3)"""
    rays = add_ones(normalize_points(points, K))
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def kabsch_rotation(f1, f2):
    """метод Кабша: поворот R, который лучше всего переводит лучи f1 в f2. f1, f2 — массивы (N, 3). Возвращает матрицу 3x3 такую, что f2 ≈ R @ f1"""
    # матрица связи двух наборов лучей
    H = f1.T @ f2
    u, _, vt = np.linalg.svd(H)
    # поправка, чтобы получился поворот, а не зеркальное отражение
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def estimate_rotation_ransac(pts1, pts2, K, iterations=200, threshold_px=1.5, seed=0):
    """поворот камеры между кадрами, когда она почти не сместилась. Если сдвига нет, лучи к одним и тем же точкам связаны только поворотом: f2 = R @ f1. Поворот ищется методом RANSAC по двум случайным парам лучей. Возвращает (R, маска согласованных пар)"""
    n = len(pts1)
    if n < 2:
        return None, np.zeros(n, dtype=bool)

    # лучи к точкам на двух кадрах
    f1, f2 = bearing_vectors(pts1, K), bearing_vectors(pts2, K)
    # допустимая ошибка луча (угол в радианах)
    threshold = threshold_px / float(K[0, 0])

    # случайные пары лучей
    rng = np.random.default_rng(seed)
    samples = np.argsort(rng.random((iterations, n)), axis=1)[:, :2]

    # перебор гипотез
    best_inliers, best_count = None, -1
    for sample in samples:
        R = kabsch_rotation(f1[sample], f2[sample])
        # ошибка: расстояние между повёрнутым лучом и лучом второго кадра
        errors = np.linalg.norm(f1 @ R.T - f2, axis=1)
        inliers = errors < threshold
        if inliers.sum() > best_count:
            best_inliers, best_count = inliers, inliers.sum()
    inliers = best_inliers
    if inliers.sum() < 2:
        return None, np.zeros(n, dtype=bool)

    # уточнение поворота по всем согласованным лучам
    R = kabsch_rotation(f1[inliers], f2[inliers])
    refined = np.linalg.norm(f1 @ R.T - f2, axis=1) < threshold
    if refined.sum() >= inliers.sum():
        inliers = refined
        R = kabsch_rotation(f1[inliers], f2[inliers])
    return R, inliers


# монокулярная визуальная одометрия: накопление траектории по кадрам камеры

class VOConfig:
    """настройки одометрии"""

    def __init__(
        self,
        frontend="klt",
        estimator="opencv",
        matcher="own",
        n_features=2000,
        ransac_iterations=500,
        threshold_px=1.0,
        min_step_m=0.01,
        rotation_only_below_m=0.1,
        use_rotation_only=True,
        min_inliers=30,
        seed=0,
        speed_scale_error=0.0,
        speed_noise_mps=0.0,
    ):
        self.frontend = frontend  # 'klt' (optical flow) или 'orb'
        self.estimator = estimator  # 'opencv' (5 точек) или 'own' (свой RANSAC)
        self.matcher = matcher  # сопоставление дескрипторов ORB: 'own' или 'opencv'
        self.n_features = n_features
        self.ransac_iterations = ransac_iterations
        self.threshold_px = threshold_px
        self.min_step_m = min_step_m  # ниже этого шага автомобиль считается стоящим
        self.rotation_only_below_m = rotation_only_below_m  # ниже этого шага ищется только поворот
        self.use_rotation_only = use_rotation_only  # выключается для сравнения «до оптимизации»
        self.min_inliers = min_inliers
        self.seed = seed
        # ошибка колёсного датчика скорости: доля от скорости и шум, м/с
        self.speed_scale_error = speed_scale_error
        self.speed_noise_mps = speed_noise_mps

    @staticmethod
    def from_dict(values):
        return VOConfig(**(values or {}))


def wheel_speeds(speeds, scale_error=0.0, noise_mps=0.0, seed=0):
    """имитация колёсного датчика скорости: настоящая скорость с ошибкой масштаба и шумом. В KITTI raw колёсного датчика нет, поэтому за настоящую скорость берётся эталон OXTS, а ошибки датчика добавляются отдельно. Эти ошибки не зависят от GPS: при сбое GPS датчик работает так же, как до сбоя"""
    rng = np.random.default_rng(seed)
    measured = np.abs(speeds) * (1.0 + scale_error) + rng.normal(0.0, noise_mps, len(speeds))
    # скорость не бывает отрицательной
    return np.clip(measured, 0.0, None)


class VOResult:
    """результат одометрии на заезде: позы камеры и автомобиля по кадрам"""

    def __init__(self, poses_cam, poses_imu, frames, steps, config):
        self.poses_cam = poses_cam  # T_world_cam, (N, 4, 4)
        self.poses_imu = poses_imu  # T_world_imu, (N, 4, 4)
        self.frames = frames  # номера кадров заезда
        self.steps = steps  # служебная информация по шагам
        self.config = config

    @property
    def positions(self):
        return self.poses_imu[:, :3, 3]

    def status_counts(self):
        counts = {}
        for step in self.steps:
            counts[step["status"]] = counts.get(step["status"], 0) + 1
        return counts


class MonoVO:
    """оценка относительного движения камеры между двумя кадрами"""

    def __init__(self, K, config=None, frontend=None):
        self.K = np.asarray(K, dtype=np.float64)
        self.config = config or VOConfig()
        # способ поиска одинаковых точек на двух кадрах
        self.frontend = frontend or make_frontend(
            self.config.frontend, self.config.n_features, self.config.matcher
        )
        # поворот на прошлом шаге (нужен, если текущий шаг оценить не удалось)
        self._last_rotation = np.eye(3)

    def _estimate(self, pts1, pts2):
        # собственный RANSAC или библиотечный алгоритм по настройке
        if self.config.estimator == "own":
            return estimate_essential_ransac(
                pts1,
                pts2,
                self.K,
                iterations=self.config.ransac_iterations,
                threshold_px=self.config.threshold_px,
                seed=self.config.seed,
            )
        if self.config.estimator == "opencv":
            return estimate_essential_opencv(pts1, pts2, self.K, self.config.threshold_px)
        raise ValueError(f"Неизвестный estimator: {self.config.estimator!r}")

    def _motion_model(self, step_m):
        """запасная модель: поворот как на прошлом шаге, сдвиг вперёд на step_m"""
        T = np.eye(4)
        T[:3, :3] = self._last_rotation
        T[2, 3] = step_m
        return T

    def _rotation_only(self, pts1, pts2, step_m, info):
        """шаг при малом сдвиге: поворот по лучам, сдвиг вперёд на step_m"""
        # оптимизация 1
        # Было: при малом сдвиге камеры поворот брался с прошлого шага, и курс терялся.
        # Стало: поворот оценивается отдельно по лучам (метод Кабша с RANSAC).
        if not self.config.use_rotation_only:
            # вариант «до оптимизации» оставлен для сравнения
            info["status"] = "motion_model"
            return self._motion_model(step_m), info
        # поворот камеры по лучам
        R, inliers = estimate_rotation_ransac(pts1, pts2, self.K, seed=self.config.seed)
        if R is None or inliers.sum() < self.config.min_inliers:
            info["status"] = "motion_model"
            return self._motion_model(step_m), info
        # поворот найден: сдвиг считаем направленным вперёд
        info["status"] = "rotation_only"
        info["inliers"] = int(inliers.sum())
        T = np.eye(4)
        T[:3, :3] = R.T
        T[2, 3] = step_m
        # R и t описывают переход точек из первого кадра во второй; движение камеры — обратное
        self._last_rotation = R.T
        return T, info

    def step(self, prev_gray, cur_gray, step_m, mask=None, cur_mask=None):
        """возвращает (T_rel, info): позу текущей камеры в системе предыдущей"""
        info = {"matches": 0, "inliers": 0, "status": "ok"}
        # одинаковые точки на прошлом и текущем кадре
        pts1, pts2 = self.frontend.track(prev_gray, cur_gray, mask, cur_mask)
        info["matches"] = int(len(pts1))

        # автомобиль стоит - положение не меняется
        if step_m < self.config.min_step_m:
            info["status"] = "stationary"
            self._last_rotation = np.eye(3)
            return np.eye(4), info

        # если точек слишком мало, то используем запасную модель движения
        if len(pts1) < self.config.min_inliers:
            info["status"] = "few_matches"
            return self._motion_model(step_m), info

        # сдвиг очень мал - направление сдвига не определить, ищем только поворот
        if step_m < self.config.rotation_only_below_m:
            return self._rotation_only(pts1, pts2, step_m, info)

        # существенная матрица по парам точек
        E, inliers = self._estimate(pts1, pts2)
        if E is None or inliers.sum() < self.config.min_inliers:
            return self._rotation_only(pts1, pts2, step_m, info)

        # поворот и направление сдвига камеры
        R, t, count = recover_relative_pose(E, pts1, pts2, self.K, inliers)
        info["inliers"] = count
        rotation = R.T
        direction = -R.T @ t  # направление движения камеры
        # проверка: автомобиль едет вперёд, значит камера должна сместиться вперёд
        if count < self.config.min_inliers or direction[2] <= 0:
            # вырожденная оценка (малый сдвиг) или «движение назад»
            return self._rotation_only(pts1, pts2, step_m, info)

        T = np.eye(4)
        T[:3, :3] = rotation
        # длина шага берётся из скорости автомобиля (по одной камере масштаб не определить)
        T[:3, 3] = direction * step_m
        self._last_rotation = rotation
        return T, info


def visual_odometry(drive, config=None, start=0, end=None, masks=None, frontend=None, progress=None):
    """одометрия на заезде (объект с интерфейсом KittiRawDrive). Начальная поза берётся из эталона: до потери GPS положение и курс известны"""
    if not isinstance(config, VOConfig):
        config = VOConfig.from_dict(config)
    end = len(drive) if end is None else min(end, len(drive))
    if end - start < 2:
        raise ValueError("Для одометрии нужно не менее двух кадров")

    # одометрия и длины шагов между кадрами (скорость по датчику * время)
    vo = MonoVO(drive.calib.K, config, frontend)
    speeds = wheel_speeds(drive.speeds, config.speed_scale_error, config.speed_noise_mps, config.seed)
    step_lengths = speeds[start + 1 : end] * np.diff(drive.timestamps[start:end])

    poses_cam = np.tile(np.eye(4), (end - start, 1, 1))
    # начальная поза известна: до потери GPS положение и курс заданы
    poses_cam[0] = drive.poses_cam[start]
    steps = []

    prev_gray = drive.load_gray(start)
    prev_mask = masks(start) if masks else None
    for i in range(1, end - start):
        cur_gray = drive.load_gray(start + i)
        cur_mask = masks(start + i) if masks else None
        T_rel, info = vo.step(prev_gray, cur_gray, float(step_lengths[i - 1]), prev_mask, cur_mask)
        # новая поза = старая поза, умноженная на перемещение за шаг
        poses_cam[i] = poses_cam[i - 1] @ T_rel
        info["frame"] = start + i
        steps.append(info)
        prev_gray, prev_mask = cur_gray, cur_mask
        if progress:
            progress(i, end - start - 1)

    # от позы камеры к позе автомобиля
    poses_imu = poses_cam @ drive.calib.T_cam_imu
    return VOResult(
        poses_cam=poses_cam,
        poses_imu=poses_imu,
        frames=np.arange(start, end),
        steps=steps,
        config=vars(config),
    )
