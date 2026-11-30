"""интеграционные тесты: модули работают вместе. Одометрия проверяется на синтетическом заезде с известным ответом, фильтр Калмана -
на траектории с дрейфом одометрии и сбоями GPS, конвейер - на маленьком заезде"""

import numpy as np
import pytest

from navcore.kitti import Calibration, rotation_from_rpy
from navcore.metrics import trajectory_report
from navcore.odometry import visual_odometry, VOConfig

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
        return index  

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
