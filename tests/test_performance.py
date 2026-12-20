"""тесты производительности: основные алгоритмы укладываются в отведённое время. Пороги взяты с большим запасом (чтобы тесты проходили на любом компьютере)"""
import time

import numpy as np

from navcore.fusion import PoseEKF
from navcore.tracker import Tracker
from navcore.odometry import estimate_essential_ransac


def measure(function, repeats=3):
    """наименьшее время выполнения функции из нескольких попыток, секунды"""
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - started)
    return best


def test_ransac_speed():
    # 800 пар точек, 500 итераций - рабочие настройки одометрии
    rng = np.random.default_rng(1)
    K = np.array([[700.0, 0, 600.0], [0, 700.0, 180.0], [0, 0, 1.0]])
    pts1 = rng.uniform([0, 0], [1200, 370], (800, 2))
    pts2 = pts1 + rng.normal(0, 2, (800, 2))
    assert measure(lambda: estimate_essential_ransac(pts1, pts2, K, iterations=500)) < 3.0


def test_ekf_step_speed():
    # шаг фильтра должен быть намного быстрее периода кадров (0.1 с)
    ekf = PoseEKF(0.0, 0.0, 0.0)

    def thousand_steps():
        for _ in range(1000):
            ekf.predict(0.5, 0.0, 0.01)
            ekf.update(ekf.position, 1.0)

    assert measure(thousand_steps) / 1000 < 0.002


def test_tracker_speed():
    # 30 объектов на кадре - больше, чем встречается на заездах
    rng = np.random.default_rng(3)
    boxes = [[x, 100.0, x + 40.0, 140.0] for x in rng.uniform(0, 1100, 30)]
    frame = {"boxes": boxes, "scores": [0.9] * 30, "labels": ["Car"] * 30}
    tracker = Tracker()
    assert measure(lambda: tracker.update(frame), repeats=10) < 0.1
