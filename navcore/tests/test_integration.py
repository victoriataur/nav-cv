"""интеграционные тесты: модули работают вместе. Одометрия проверяется на синтетическом заезде с известным ответом, фильтр Калмана - на траектории с дрейфом одометрии и сбоями GPS, конвейер - на маленьком заезде"""
import json

import numpy as np
import pytest

from navcore.config import load_config
from navcore.fusion import compare_methods, integrate_motion, relative_motion_2d
from navcore.gps import GpsFault, GpsScenario, simulate_gps
from navcore.kitti import Calibration, KittiRawDrive, rotation_from_rpy
from navcore.metrics import trajectory_report
from navcore.odometry import visual_odometry, VOConfig
from navcore.pipeline import run_pipeline
from tests.conftest import DATE, DRIVE
from tests.conftest import N_FRAMES as DRIVE_FRAMES

# одометрия на синтетическом заезде

N_FRAMES = 60
DT = 0.1
SPEED = 8.0
RADIUS = 40.0
K = np.array([[700.0, 0, 600.0], [0, 700.0, 180.0], [0, 0, 1.0]])
# камера смотрит вперёд: ось z камеры = ось x автомобиля
R_CAM_IMU = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])


class SyntheticDrive:
    """автомобиль едет по дуге, объект повторяет интерфейс KittiRawDrive"""

    def __init__(self):
        T_cam_imu = np.eye(4)
        T_cam_imu[:3, :3] = R_CAM_IMU
        self.calib = Calibration(K=K, P=np.hstack([K, np.zeros((3, 1))]),
                                 T_cam_imu=T_cam_imu, image_size=(1200, 360), baseline=0.54)
        self.timestamps = np.arange(N_FRAMES) * DT
        self.speeds = np.full(N_FRAMES, SPEED)

        distance = np.concatenate([[0.0], np.cumsum(self.speeds[1:] * DT)])
        angle = distance / RADIUS
        self.poses_imu = np.tile(np.eye(4), (N_FRAMES, 1, 1))
        for i in range(N_FRAMES):
            self.poses_imu[i, :3, :3] = rotation_from_rpy(0, 0, angle[i])
            self.poses_imu[i, :3, 3] = [RADIUS * np.sin(angle[i]), RADIUS * (1 - np.cos(angle[i])), 0]
        self.poses_cam = self.poses_imu @ np.linalg.inv(T_cam_imu)

        rng = np.random.default_rng(0)
        self.points = np.stack(
            [rng.uniform(-30, 90, 4000), rng.uniform(-30, 90, 4000), rng.uniform(-1.5, 6, 4000)], axis=1
        )

    def __len__(self):
        return N_FRAMES

    def load_gray(self, index):
        return index  # «кадр» — это просто его номер

    def project(self, index):
        """проекции точек сцены на кадр (пиксели, признак видимости)"""
        T_cam_world = np.linalg.inv(self.poses_cam[index])
        cam = self.points @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
        depth = cam[:, 2]
        uv = (cam @ K.T)[:, :2] / np.maximum(depth[:, None], 1e-6)
        visible = (depth > 2) & (depth < 60) & (uv[:, 0] > 0) & (uv[:, 0] < 1200) \
            & (uv[:, 1] > 0) & (uv[:, 1] < 360)
        return uv, visible


class ProjectionFrontend:
    """фронтенд с идеальными соответствиями и долей ошибочных пар"""

    def __init__(self, drive, outlier_ratio=0.2, noise_px=0.2):
        self.drive, self.outlier_ratio, self.noise_px = drive, outlier_ratio, noise_px
        self.rng = np.random.default_rng(1)

    def track(self, prev, cur, mask=None, cur_mask=None):
        uv1, vis1 = self.drive.project(prev)
        uv2, vis2 = self.drive.project(cur)
        both = vis1 & vis2
        pts1 = uv1[both] + self.rng.normal(0, self.noise_px, (both.sum(), 2))
        pts2 = uv2[both] + self.rng.normal(0, self.noise_px, (both.sum(), 2))
        bad = self.rng.random(len(pts2)) < self.outlier_ratio
        pts2[bad] = self.rng.uniform([0, 0], [1200, 360], (bad.sum(), 2))
        return pts1.astype(np.float32), pts2.astype(np.float32)


@pytest.mark.parametrize("estimator", ["own", "opencv"])
def test_vo_follows_arc(estimator):
    drive = SyntheticDrive()
    result = visual_odometry(drive, VOConfig(estimator=estimator), frontend=ProjectionFrontend(drive))
    report = trajectory_report(result.poses_imu, drive.poses_imu)
    assert result.status_counts() == {"ok": N_FRAMES - 1}
    assert report["path_length_m"] == pytest.approx(SPEED * DT * (N_FRAMES - 1), rel=1e-3)
    assert report["final_error_percent"] < 2.0
    assert report["ate_rmse_m"] < 0.5
    assert report["rpe_rot_rmse_deg"] < 0.5


# фильтр Калмана при сбоях GPS

N = 1200  # 120 с


def make_run(seed=0, scale_error=1.02, yaw_drift_deg_per_step=0.004):
    """эталонные позы (S-образный маршрут) и позы «одометрии» с дрейфом"""
    rng = np.random.default_rng(seed)
    t = np.arange(N) * DT
    speed = 6.0 + 2.0 * np.sin(t / 9.0)
    yaw_rate = 0.12 * np.sin(t / 7.0)
    motion = np.stack([speed[1:] * DT, np.zeros(N - 1), yaw_rate[1:] * DT], axis=1)
    reference = integrate_motion(np.zeros(2), 0.3, motion)

    noisy = motion.copy()
    noisy[:, 0] *= scale_error
    noisy[:, 2] += np.radians(yaw_drift_deg_per_step) + rng.normal(0, np.radians(0.05), N - 1)
    odometry = integrate_motion(np.zeros(2), 0.3, noisy)

    def poses(states):
        result = np.tile(np.eye(4), (len(states), 1, 1))
        c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
        result[:, 0, 0], result[:, 0, 1], result[:, 1, 0], result[:, 1, 1] = c, -s, s, c
        result[:, :2, 3] = states[:, :2]
        return result

    return t, poses(reference), poses(odometry)


def run(scenario, seed=0):
    t, reference, odometry = make_run(seed)
    gps = simulate_gps(reference[:, :2, 3], t, scenario, sigma=1.0, rate_hz=1.0, seed=seed)
    result = compare_methods(reference[:, :2, 3], t, relative_motion_2d(odometry), gps, 0.3, scenario)
    return result["summary"], result["fusion"]


def test_fusion_survives_outage():
    summary, fusion = run(GpsScenario("o", "o", [GpsFault("outage", 30.0, 60.0)]))
    assert summary["gps_only"]["fault_max_m"] > 100.0         # без датчиков положение «замерло»
    assert summary["fusion"]["fault_max_m"] < 10.0
    assert summary["fusion"]["fault_max_m"] < summary["vo_only"]["fault_max_m"]
    # после возвращения сигнала ошибка снова мала, монитор не отвергает исправный GPS навсегда
    _, reference, _ = make_run()
    assert np.linalg.norm(fusion.states[-1, :2] - reference[-1, :2, 3]) < 3.0
    assert fusion.counts["accepted"] + fusion.counts["forced"] >= 85
    assert "LOST" in fusion.status and fusion.status[-1] == "GOOD"


def test_monitor_rejects_jumps():
    scenario = GpsScenario("j", "j", [GpsFault("jump", 30.0, 34.0, offset=(15.0, -10.0))])
    summary, fusion = run(scenario)
    jumped = [k for k in range(N) if 30.0 <= k * DT < 34.0 and fusion.decisions[k] != "missing"]
    assert len(jumped) == 4
    assert all(fusion.decisions[k] == "outlier" for k in jumped)       # все смещённые измерения отброшены
    assert fusion.counts["outlier"] <= 6                               # ложных отказов почти нет
    assert summary["fusion"]["fault_max_m"] < 3.0
    assert summary["gps_only"]["fault_max_m"] > 15.0


# единый конвейер

def test_pipeline_runs_on_drive(fake_kitti_root, tmp_path):
    """конвейер проходит заезд целиком и сохраняет видео, журнал и сводку"""
    drive = KittiRawDrive(fake_kitti_root, DATE, DRIVE, camera=2)
    config = load_config()
    box = {"boxes": [[40.0, 15.0, 60.0, 30.0]], "scores": [0.9], "labels": ["Car"]}
    detections = [box] * DRIVE_FRAMES
    scenario = GpsScenario("outage", "Отключение", [GpsFault("outage", 1.0, 3.0)])

    out = tmp_path / "pipeline"
    summary = run_pipeline(drive, detections, config, scenario, out_dir=out)
    assert summary["frames"] == DRIVE_FRAMES
    assert summary["gps_lost_frames"] > 0
    assert summary["tracks_total"] == 1
    assert set(summary["ms_per_frame"]) == {"vo", "fusion", "tracking"}
    assert (out / "pipeline.mp4").stat().st_size > 0

    records = json.loads((out / "frames.json").read_text())
    assert len(records) == DRIVE_FRAMES
    assert {"LOST", "GOOD"} <= {r["gps"] for r in records}
    assert all(np.isfinite([r["x"], r["y"], r["error_m"]]).all() for r in records)
    assert json.loads((out / "summary.json").read_text())["scenario"] == "Отключение"
