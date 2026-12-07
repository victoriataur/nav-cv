"""модульные тесты: отдельные алгоритмы на примерах с известным ответом"""

import cv2
import numpy as np
import pytest

from navcore.config import load_config
from navcore.fusion import EkfConfig, initial_heading, integrate_motion, PoseEKF, wrap_angle
from navcore.gps import GpsMonitor, GpsScenario, simulate_gps
from navcore.kitti import latlon_to_mercator, mercator_scale, mercator_to_latlon
from navcore.metrics import evaluate_class, iou_matrix, rotation_angle_deg
from navcore.odometry import (
    bearing_vectors,
    estimate_essential_opencv,
    estimate_essential_ransac,
    estimate_rotation_ransac,
    recover_relative_pose,
    wheel_speeds,
)
from navcore.tracker import Tracker

# данные и настройки

def test_mercator_roundtrip():
    scale = mercator_scale(49.0)
    x, y = latlon_to_mercator([49.0, 49.01], [8.4, 8.42], scale)
    lat, lon = mercator_to_latlon(x, y, scale)
    assert np.allclose(lat, [49.0, 49.01], atol=1e-10)
    assert np.allclose(lon, [8.4, 8.42], atol=1e-10)


def test_config_missing_keys_use_defaults(tmp_path):
    """неполный файл настроек не должен ломать загрузку"""
    partial = tmp_path / "partial.yaml"
    partial.write_text("data:\n  camera: 3\n", encoding="utf-8")
    config = load_config(partial)
    assert config["data"]["camera"] == 3
    assert config["data"]["date"] == "2011_09_30"
    assert config["results_dir"].endswith("results")


# одометрия

K = np.array([[700.0, 0, 600.0], [0, 700.0, 180.0], [0, 0, 1.0]])


def make_scene(n=300, seed=0, yaw=0.03, direction=(0.1, -0.02, 1.0)):
    """случайные точки сцены и их проекции на два кадра. Камера 2 получена из камеры 1 поворотом вокруг вертикальной оси и сдвигом"""
    rng = np.random.default_rng(seed)
    points = np.stack(
        [rng.uniform(-8, 8, n), rng.uniform(-2, 2, n), rng.uniform(6, 40, n)], axis=1
    )
    R_cam2_in_cam1 = cv2.Rodrigues(np.array([0.0, yaw, 0.0]))[0]
    center = np.array(direction, dtype=float)
    center /= np.linalg.norm(center)
    R = R_cam2_in_cam1.T
    t = -R @ center
    points2 = points @ R.T + t

    def project(p):
        uv = p @ K.T
        return uv[:, :2] / uv[:, 2:3]

    return project(points), project(points2), R, t


@pytest.mark.parametrize("estimator", ["own", "opencv"])
def test_ransac_recovers_pose_with_outliers(estimator):
    pts1, pts2, R_true, t_true = make_scene(n=400, seed=4)
    rng = np.random.default_rng(5)
    pts1 = pts1 + rng.normal(0, 0.2, pts1.shape)
    pts2 = pts2 + rng.normal(0, 0.2, pts2.shape)
    outliers = rng.choice(400, 120, replace=False)  # 30 % ошибочных пар
    pts2[outliers] = rng.uniform([0, 0], [1200, 370], (120, 2))

    if estimator == "own":
        E, inliers = estimate_essential_ransac(pts1, pts2, K, iterations=500, seed=0)
    else:
        E, inliers = estimate_essential_opencv(pts1, pts2, K)
    assert E is not None
    assert inliers.sum() > 230
    assert inliers[outliers].mean() < 0.15

    R, t, count = recover_relative_pose(E, pts1, pts2, K, inliers)
    assert count > 200
    assert rotation_angle_deg(R @ R_true.T) < 0.5
    assert np.degrees(np.arccos(np.clip(t @ t_true, -1, 1))) < 3.0


def test_rotation_ransac_pure_rotation_with_outliers():
    pts1, pts2, R_true, _ = make_scene(n=300, seed=13, yaw=0.04, direction=(0, 0, 1e-9))
    # сдвиг пренебрежимо мал: пересчитываем pts2 как чистый поворот
    f2 = bearing_vectors(pts1, K) @ R_true.T
    pts2 = (f2 @ K.T)[:, :2] / (f2 @ K.T)[:, 2:3]
    rng = np.random.default_rng(14)
    outliers = rng.choice(300, 90, replace=False)
    pts2[outliers] = rng.uniform([0, 0], [1200, 370], (90, 2))
    R, inliers = estimate_rotation_ransac(pts1, pts2, K)
    assert rotation_angle_deg(R @ R_true.T) < 0.05
    assert inliers.sum() >= 205 and inliers[outliers].mean() < 0.1


def test_wheel_speeds_scale_error_and_noise():
    speeds = np.full(1000, 10.0)
    # без ошибки датчик показывает настоящую скорость
    assert np.allclose(wheel_speeds(speeds), speeds)
    # ошибка масштаба 3 % и шум 0,1 м/с
    measured = wheel_speeds(speeds, scale_error=0.03, noise_mps=0.1, seed=1)
    assert abs(measured.mean() - 10.3) < 0.02 and 0.08 < measured.std() < 0.12
    # отрицательной скорости не бывает
    assert wheel_speeds(np.zeros(10), noise_mps=1.0).min() >= 0.0


# фильтр Калмана и монитор GPS

def test_ekf_update_pulls_towards_measurement():
    ekf = PoseEKF(0.0, 0.0, 0.0, EkfConfig(init_sigma_xy_m=10.0))
    d2 = ekf.update(np.array([3.0, 4.0]), sigma=0.1)
    assert d2 > 0
    assert np.allclose(ekf.position, [3.0, 4.0], atol=0.01)


def test_monitor_decisions():
    monitor = GpsMonitor()
    assert monitor.decide(0.0, False) == "missing"
    assert monitor.decide(1.0, True, 1.0, 2.0) == "accepted"
    assert monitor.decide(2.0, True, 50.0, 2.0) == "low_accuracy"
    assert monitor.decide(3.0, True, 1.0, 100.0) == "outlier"
    assert monitor.counts == {"missing": 1, "low_accuracy": 1, "outlier": 1, "accepted": 1, "forced": 0}


def test_initial_heading_from_odometry_and_gps():
    # поворот по дуге: курс нельзя найти по прямой между первыми точками GPS
    motion = np.tile([0.5, 0.0, 0.01], (100, 1))
    true_path = integrate_motion(np.zeros(2), 1.2, motion)
    t = np.arange(101) * 0.1
    scenario = GpsScenario("nominal", "GPS исправен")
    gps = simulate_gps(true_path[:, :2], t, scenario, sigma=0.5, rate_hz=1.0, seed=3)
    heading = initial_heading(motion, gps, 100)
    assert abs(wrap_angle(heading - 1.2)) < np.radians(3)


# метрики детекции

def test_iou_known_values():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 5, 5]]
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0, 0.25]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 4)


def _gt(boxes, labels=None, ignore=()):
    return {"boxes": boxes, "labels": labels or ["Car"] * len(boxes), "ignore": list(ignore)}


def _pred(boxes, scores, labels=None):
    return {"boxes": boxes, "scores": scores, "labels": labels or ["Car"] * len(boxes)}


def test_false_positive_and_miss():
    truth = [_gt([[0, 0, 10, 10], [50, 50, 60, 60]])]
    # верная рамка (0.9), ложная с большей уверенностью, чем ничего (0.8); второй объект пропущен
    preds = [_pred([[0, 0, 10, 10], [100, 100, 110, 110]], [0.9, 0.8])]
    result = evaluate_class(truth, preds, "Car")
    assert result["ap"] == pytest.approx(0.5)
    assert (result["precision"], result["recall"]) == (1.0, 0.5)   # рабочая точка: порог 0.9
    assert (result["n_gt"], result["n_pred"]) == (2, 2)


# трекер

def frame(boxes, scores=None, labels=None):
    return {"boxes": boxes, "scores": scores or [0.9] * len(boxes), "labels": labels or ["Car"] * len(boxes)}


def test_tracker_keeps_ids_of_two_objects():
    tracker = Tracker()
    ids = []
    for step in range(10):
        a = [100 + 6 * step, 100, 160 + 6 * step, 150]       # едет вправо
        b = [500 - 6 * step, 100, 560 - 6 * step, 150]       # едет влево
        tracks = tracker.update(frame([a, b]))
        ids.append(sorted((t.id, round(t.box()[0])) for t in tracks))
    assert ids[0] == []                                      # трек подтверждается со второго кадра
    assert [i for i, _ in ids[-1]] == [1, 2]
    assert ids[-1][0][1] > ids[1][0][1]                      # объект 1 сместился вправо
    assert tracker.next_id == 3                              # новых треков не появилось
