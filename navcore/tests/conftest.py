"""синтетический заезд в формате KITTI raw. Автомобиль едет по окружности радиуса 50 м со скоростью 10 м/с"""

from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from navcore.kitti import (
    OXTS_FIELDS,
    latlon_to_mercator,
    mercator_scale,
    mercator_to_latlon,
)

DATE = "2011_09_30"
DRIVE = "0001"
N_FRAMES = 40
DT = 0.1
RADIUS = 50.0
SPEED = 10.0
LAT0, LON0, ALT0 = 49.0, 8.4, 115.0

# калибровка, близкая к реальной KITTI: камера смотрит вперёд по оси x IMU
CAM_TO_CAM = """calib_time: 09-Jan-2012 14:00:15
S_rect_02: 1.242000e+03 3.750000e+02
R_rect_00: 1 0 0 0 1 0 0 0 1
P_rect_00: 7.0e+02 0 6.0e+02 0 0 7.0e+02 1.8e+02 0 0 0 1 0
P_rect_01: 7.0e+02 0 6.0e+02 -3.78e+02 0 7.0e+02 1.8e+02 0 0 0 1 0
P_rect_02: 7.0e+02 0 6.0e+02 4.2e+01 0 7.0e+02 1.8e+02 0 0 0 1 0
P_rect_03: 7.0e+02 0 6.0e+02 -3.36e+02 0 7.0e+02 1.8e+02 0 0 0 1 0
"""
VELO_TO_CAM = """calib_time: 15-Mar-2012 11:37:16
R: 0 -1 0 0 0 -1 1 0 0
T: 0.0 -0.08 -0.27
"""
IMU_TO_VELO = """calib_time: 25-May-2012 16:47:16
R: 1 0 0 0 1 0 0 0 1
T: -0.81 0.32 -0.80
"""


def circle_ground_truth():
    """точные положения (N, 2) и курс (N,) для движения по окружности."""
    t = np.arange(N_FRAMES) * DT
    angle = SPEED * t / RADIUS
    xy = np.stack([RADIUS * np.sin(angle), RADIUS * (1.0 - np.cos(angle))], axis=1)
    return xy, angle


def _stamp(base: datetime, seconds: float) -> str:
    moment = base + timedelta(seconds=seconds)
    return moment.strftime("%Y-%m-%d %H:%M:%S.%f") + "000"


def build_fake_kitti(tmp_path):
    """создаёт на диске синтетический заезд и возвращает корень данных"""
    date_dir = tmp_path / DATE
    drive_dir = date_dir / f"{DATE}_drive_{DRIVE}_sync"
    (drive_dir / "oxts" / "data").mkdir(parents=True)
    (drive_dir / "image_02" / "data").mkdir(parents=True)

    (date_dir / "calib_cam_to_cam.txt").write_text(CAM_TO_CAM)
    (date_dir / "calib_velo_to_cam.txt").write_text(VELO_TO_CAM)
    (date_dir / "calib_imu_to_velo.txt").write_text(IMU_TO_VELO)

    xy, yaw = circle_ground_truth()
    scale = mercator_scale(LAT0)
    x0, y0 = latlon_to_mercator(LAT0, LON0, scale)
    lat, lon = mercator_to_latlon(xy[:, 0] + x0, xy[:, 1] + y0, scale)

    base = datetime(2011, 9, 30, 12, 0, 0)
    stamps = []
    for i in range(N_FRAMES):
        row = dict.fromkeys(OXTS_FIELDS, 0.0)
        row.update(lat=lat[i], lon=lon[i], alt=ALT0, yaw=yaw[i], vf=SPEED,
                   ve=SPEED * np.cos(yaw[i]), vn=SPEED * np.sin(yaw[i]), numsats=9)
        line = " ".join(f"{row[name]:.12f}" for name in OXTS_FIELDS)
        (drive_dir / "oxts" / "data" / f"{i:010d}.txt").write_text(line + "\n")
        image = np.full((36, 120, 3), i, dtype=np.uint8)
        cv2.imwrite(str(drive_dir / "image_02" / "data" / f"{i:010d}.png"), image)
        stamps.append(_stamp(base, i * DT))

    text = "\n".join(stamps) + "\n"
    (drive_dir / "oxts" / "timestamps.txt").write_text(text)
    (drive_dir / "image_02" / "timestamps.txt").write_text(text)
    return tmp_path


@pytest.fixture
def fake_kitti_root(tmp_path):
    return build_fake_kitti(tmp_path)
