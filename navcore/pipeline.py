"""единый конвейер: кадр за кадром от изображения до оценки положения. Порядок обработки кадра: изображение -> одометрия -> GPS и монитор -> фильтр Калмана -> детекции -> трекер"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from navcore.fusion import alignment_done, EkfConfig, gps_only_track, heading_after_alignment, PoseEKF
from navcore.gps import GpsMonitor, MonitorConfig, simulate_gps
from navcore.odometry import MonoVO, VOConfig, wheel_speeds
from navcore.plots import draw_frame
from navcore.tracker import Tracker

def camera_motion_to_vehicle(T_cam, T_cam_imu):
    """перемещение камеры между кадрами -> перемещение автомобиля (dx, dy, поворот)"""
    T = np.linalg.inv(T_cam_imu) @ T_cam @ T_cam_imu
    return T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])


class NavigationSystem:
    """все модули системы вместе. Метод process_frame обрабатывает один кадр"""

    def __init__(self, drive, config, scenario=None):
        self.drive = drive
        self.K = drive.calib.K
        self.reference = drive.poses_imu
        # измерения GPS со сбоем по сценарию
        self.gps = simulate_gps(self.reference[:, :2, 3], drive.timestamps, scenario,
                                sigma=config["gps"]["sigma_m"], rate_hz=config["gps"]["rate_hz"], seed=0)
        # одометрия и скорость по колёсному датчику
        vo_config = VOConfig.from_dict(config["vo"])
        self.vo = MonoVO(self.K, vo_config)
        self.speeds = wheel_speeds(drive.speeds, vo_config.speed_scale_error, vo_config.speed_noise_mps, vo_config.seed)
        self.previous_gray = None
        # начальная выставка: пока она идёт, положение берётся по GPS, а перемещения запоминаются
        self.gps_track = gps_only_track(self.gps, drive.timestamps)
        self.motions = []
        self.heading = 0.0
        # фильтр Калмана стартует после выставки
        self.ekf = None
        self.ekf_config = EkfConfig.from_dict(config.get("ekf"))
        self.monitor = GpsMonitor(MonitorConfig.from_dict(config.get("monitor")))
        # трекер объектов
        self.tracker = Tracker()
        # время работы каждого этапа
        self.stage_time = {"vo": 0.0, "fusion": 0.0, "tracking": 0.0}

    # этапы обработки кадра

    def odometry_step(self, k, gray):
        """1. Перемещение автомобиля с прошлого кадра по камере"""
        motion, status = None, "start"
        if k > 0:
            # длина шага по скорости автомобиля
            t = self.drive.timestamps
            step_m = self.speeds[k] * (t[k] - t[k - 1])
            T_cam, info = self.vo.step(self.previous_gray, gray, step_m)
            # движение камеры -> движение автомобиля
            motion = camera_motion_to_vehicle(T_cam, self.drive.calib.T_cam_imu)
            status = info["status"]
        self.previous_gray = gray
        return motion, status

    def alignment_step(self, k, motion):
        """начальная выставка: положение по GPS, курс — по направлению движения"""
        if motion is not None:
            self.motions.append(motion)
        motions = np.array(self.motions).reshape(-1, 3)
        position = self.gps_track[k]
        # курс по смещению между кадрами (пока автомобиль стоит, курс не меняется)
        if k > 0 and np.linalg.norm(position - self.gps_track[k - 1]) > 0.05:
            self.heading = float(np.arctan2(*(position - self.gps_track[k - 1])[::-1]))
        # конец выставки: курс по совмещению одометрии с GPS, старт фильтра
        if alignment_done(k, self.drive.timestamps, motions, self.gps):
            heading = heading_after_alignment(motions, self.gps, k)
            self.ekf = PoseEKF(position[0], position[1], heading, self.ekf_config)
        return np.array([position[0], position[1], self.heading])

    def fusion_step(self, k, motion):
        """2. Фильтр Калмана: прогноз по одометрии, коррекция по проверенному GPS"""
        gps, t = self.gps, self.drive.timestamps[k]
        # пока идёт выставка — положение по GPS
        if self.ekf is None:
            pose = self.alignment_step(k, motion)
            decision = self.monitor.decide(t, bool(gps.valid[k]), gps.reported_sigma[k], 0.0)
            return pose, decision
        if motion is not None:
            self.ekf.predict(*motion)
        # насколько измерение GPS согласуется с прогнозом
        d2 = self.ekf.innovation(gps.xy[k], gps.reported_sigma[k])[2] if gps.valid[k] else 0.0
        # монитор решает, использовать ли измерение
        decision = self.monitor.decide(t, bool(gps.valid[k]), gps.reported_sigma[k], d2)
        if decision == "forced":
            self.ekf.inflate_position(np.sqrt(d2) * gps.reported_sigma[k])
        if decision in ("accepted", "forced"):
            self.ekf.update(gps.xy[k], gps.reported_sigma[k])
        return self.ekf.state.copy(), decision

    def objects_step(self, detections):
        """3. Трекер: объекты с постоянными номерами между кадрами"""
        return [{"id": track.id, "label": track.label, "box": track.box()}
                for track in self.tracker.update(detections)]

    def timed(self, stage, function, *args):
        """вызывает этап и добавляет время его работы к статистике"""
        started = time.perf_counter()
        result = function(*args)
        self.stage_time[stage] += time.perf_counter() - started
        return result

    def process_frame(self, k, image, detections):
        """обрабатывает один кадр. Возвращает запись журнала и данные для видео"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        motion, vo_status = self.timed("vo", self.odometry_step, k, gray)
        pose, decision = self.timed("fusion", self.fusion_step, k, motion)
        objects = self.timed("tracking", self.objects_step, detections)

        # запись журнала: положение, ошибка, состояние GPS
        error = float(np.linalg.norm(pose[:2] - self.reference[k, :2, 3]))
        record = {
            "frame": k, "time": round(float(self.drive.timestamps[k]), 2),
            "x": round(float(pose[0]), 2), "y": round(float(pose[1]), 2),
            "error_m": round(error, 3),
            "sigma_m": round(self.ekf.position_sigma if self.ekf else float(self.gps.reported_sigma[k]), 2),
            "gps": self.monitor.status(self.drive.timestamps[k]), "gps_decision": decision,
            "vo": vo_status, "objects": len(objects),
        }
        return record, objects


class VideoRecorder:
    """запись итогового видео и трёх кадров-картинок для отчёта"""

    def __init__(self, out_dir, n_frames):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots = (n_frames // 4, n_frames // 2, 3 * n_frames // 4)
        self.writer = None

    def add(self, k, canvas):
        # видеофайл создаётся по размеру первого кадра
        if self.writer is None:
            height, width = canvas.shape[:2]
            self.writer = cv2.VideoWriter(str(self.out_dir / "pipeline.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
        self.writer.write(canvas)
        if k in self.snapshots:
            cv2.imwrite(str(self.out_dir / f"frame_{k:04d}.jpg"), canvas)

    def close(self):
        if self.writer is not None:
            self.writer.release()


def make_summary(system, records, scenario, n):
    """сводка показателей по всему заезду"""
    errors = np.array([r["error_m"] for r in records])
    total = sum(system.stage_time.values())
    summary = {
        "drive": system.drive.name,
        "scenario": scenario.title if scenario else "GPS исправен",
        "frames": n,
        "rmse_m": round(float(np.sqrt(np.mean(errors**2))), 2),
        "max_error_m": round(float(errors.max()), 2),
        "gps_lost_frames": sum(r["gps"] == "LOST" for r in records),
        "tracks_total": system.tracker.next_id - 1,
        "objects_per_frame": round(float(np.mean([r["objects"] for r in records])), 2),
        "ms_per_frame": {name: round(value / n * 1000, 1) for name, value in system.stage_time.items()},
        "fps": round(n / total, 1),
        "monitor": dict(system.monitor.counts),
    }
    # наибольшая ошибка во время сбоя
    if scenario and scenario.faults:
        timestamps = system.drive.timestamps[:n]
        start = min(f.start for f in scenario.faults)
        end = max(f.end for f in scenario.faults)
        inside = (timestamps >= start) & (timestamps < end)
        # если заезд обработан не до начала сбоя — показателя нет
        if inside.any():
            summary["fault_max_error_m"] = round(float(errors[inside].max()), 2)
    return summary


def run_pipeline(drive, detections, config, scenario=None, out_dir=None, max_frames=None, video=True):
    """обрабатывает заезд кадр за кадром и возвращает сводку показателей. detections — детекции по кадрам; scenario — сценарий сбоя GPS (None — GPS исправен); out_dir — папка для видео, журнала по кадрам и сводки"""
    n = len(drive) if max_frames is None else min(max_frames, len(drive))
    system = NavigationSystem(drive, config, scenario)
    recorder = VideoRecorder(out_dir, n) if video and out_dir is not None else None
    records, estimated = [], np.zeros((n, 2))

    # обработка кадр за кадром
    for k in range(n):
        image = drive.load_image(k)
        record, objects = system.process_frame(k, image, detections[k])
        records.append(record)
        estimated[k] = record["x"], record["y"]
        # кадр видео: камера, карта, траектория
        if recorder is not None:
            canvas = draw_frame(image, objects, record,
                                system.reference[:n, :2, 3], estimated[: k + 1], system.gps.xy[: k + 1])
            recorder.add(k, canvas)
    if recorder is not None:
        recorder.close()

    # сводка и журнал
    summary = make_summary(system, records, scenario, n)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "frames.json").write_text(json.dumps(records), encoding="utf-8")
    return summary
