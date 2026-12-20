# Автор: Тимохович В.С
# Тема ВКР: Разработка программных решений для навигации транспортных средств в условиях неустойчивого сигнала GPS на основе компьютерного зрения
"""главный файл проекта: запуск этапов обработки данных и экспериментов"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from navcore.config import load_config
from navcore.detection import detect_drive, detections_mask, Detector
from navcore.fusion import run_gps_experiment
from navcore.gps import standard_scenarios
from navcore.kitti import build_dataset_archive, ensure_drive, KittiRawDrive
from navcore.metrics import position_errors, trajectory_report
from navcore.odometry import visual_odometry, VOConfig
from navcore.pipeline import NavigationSystem, run_pipeline
from navcore.plots import draw_detections, plot_position_errors, plot_speed, plot_trajectories

# четыре варианта одометрии: способ поиска точек + способ оценки движения
VO_VARIANTS = [("klt", "own"), ("klt", "opencv"), ("orb", "own"), ("orb", "opencv")]


# вспомогательные функции

def load_drive(config, drive_id, download=True):
    """загружает заезд KITTI, при необходимости скачивает его"""
    data = config["data"]
    if download:
        ensure_drive(data["root"], data["date"], drive_id)
    return KittiRawDrive(data["root"], data["date"], drive_id, data["camera"])


def save_json(path, payload):
    """сохраняет словарь в файл JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def find_scenario(drive, name):
    """сценарий сбоя GPS по названию"""
    for scenario in standard_scenarios(float(drive.timestamps[-1])):
        if scenario.name == name:
            return scenario
    raise ValueError(f"Сценарий {name!r} не подходит для этого заезда")


# данные

def run_reference(config, drive_id, download=True):
    """эталонная траектория заезда: графики пути и скорости, сводка"""
    drive = load_drive(config, drive_id, download)
    out_dir = Path(config["results_dir"]) / "reference" / drive_id

    # график траектории по данным GPS/IMU
    plot_trajectories({"эталон (OXTS)": drive.positions},
                      title=f"Эталонная траектория, заезд {drive_id}",
                      save_path=out_dir / "trajectory.png")
    # график скорости
    plot_speed(drive.timestamps, drive.speeds, title=f"Скорость, заезд {drive_id}",
               save_path=out_dir / "speed.png")
    plt.close("all")

    # сводка: число кадров, длина пути, скорость
    summary = drive.summary()
    save_json(out_dir / "summary.json", summary)
    return summary


# визуальная одометрия

def run_vo_experiment(config, drive_id, frontend=None, estimator=None, max_frames=None,
                      download=True, drive=None):
    """одометрия на заезде: траектория, ошибка и метрики"""
    drive = drive or load_drive(config, drive_id, download)

    # настройки одометрии; вариант можно поменять параметрами
    vo_config = VOConfig.from_dict(config["vo"])
    if frontend:
        vo_config.frontend = frontend
    if estimator:
        vo_config.estimator = estimator

    # запуск одометрии с замером времени
    started = time.time()
    result = visual_odometry(drive, vo_config, end=max_frames)
    elapsed = time.time() - started

    # метрики: сравнение с эталонной траекторией
    n = len(result.frames)
    reference = drive.poses_imu[:n]
    report = trajectory_report(result.poses_imu, reference)
    report["drive"] = drive_id
    report["frontend"] = vo_config.frontend
    report["estimator"] = vo_config.estimator
    report["ms_per_frame"] = round(elapsed / max(n - 1, 1) * 1000, 1)
    report["step_status"] = result.status_counts()
    report["mean_matches"] = round(float(np.mean([s["matches"] for s in result.steps])), 1)
    report["mean_inliers"] = round(float(np.mean([s["inliers"] for s in result.steps])), 1)

    # графики: траектория и ошибка положения по времени
    name = f"{vo_config.frontend}_{vo_config.estimator}"
    out_dir = Path(config["results_dir"]) / "vo" / drive_id / name
    plot_trajectories({"эталон (OXTS)": reference[:, :3, 3], f"одометрия ({name})": result.positions},
                      title=f"Визуальная одометрия, заезд {drive_id}",
                      save_path=out_dir / "trajectory.png")
    errors = position_errors(result.positions[:, :2], reference[:, :2, 3])
    plot_position_errors(drive.timestamps[:n], {name: errors},
                         title=f"Ошибка положения без коррекции, заезд {drive_id}",
                         save_path=out_dir / "error.png")
    plt.close("all")

    # сохранение поз (нужны следующим этапам) и метрик
    np.save(out_dir / "poses_imu.npy", result.poses_imu)
    save_json(out_dir / "metrics.json", report)
    return report


def run_vo_comparison(config, drive_id, max_frames=None, download=True):
    """сравнение четырёх вариантов одометрии на одном заезде"""
    drive = load_drive(config, drive_id, download)

    # каждый вариант считается отдельно
    reports = []
    for frontend, estimator in VO_VARIANTS:
        report = run_vo_experiment(config, drive_id, frontend, estimator, max_frames, drive=drive)
        reports.append(report)
        print(f"  {frontend}+{estimator}: ATE {report['ate_rmse_m']} м, "
              f"конечная ошибка {report['final_error_percent']} %", flush=True)

    # общие графики всех вариантов
    out_dir = Path(config["results_dir"]) / "vo" / drive_id
    n = reports[0]["frames"]
    trajectories = {"эталон (OXTS)": drive.positions[:n]}
    errors = {}
    for report in reports:
        name = f"{report['frontend']}_{report['estimator']}"
        poses = np.load(out_dir / name / "poses_imu.npy")
        trajectories[name] = poses[:, :3, 3]
        errors[name] = position_errors(poses[:, :2, 3], drive.positions[:n, :2])
    plot_trajectories(trajectories, title=f"Сравнение вариантов одометрии, заезд {drive_id}",
                      save_path=out_dir / "comparison_trajectory.png")
    plot_position_errors(drive.timestamps[:n], errors,
                         title=f"Ошибка положения без коррекции, заезд {drive_id}",
                         save_path=out_dir / "comparison_error.png")
    plt.close("all")

    save_json(out_dir / "comparison.json", {"drive": drive_id, "variants": reports})
    return reports


def load_or_run_vo(config, drive, drive_id):
    """позы одометрии из сохранённого файла или новый расчёт"""
    name = f"{config['vo']['frontend']}_{config['vo']['estimator']}"
    path = Path(config["results_dir"]) / "vo" / drive_id / name / "poses_imu.npy"
    if path.exists():
        poses = np.load(path)
        # файл подходит, только если в нём столько же кадров, сколько в заезде
        if len(poses) == len(drive):
            return poses
    print(f"Расчёт одометрии, заезд {drive_id} ({name})", flush=True)
    run_vo_experiment(config, drive_id, drive=drive)
    return np.load(path)


# навигация при сбоях GPS

def run_gps_denied(config, drive_id, download=True):
    """сценарии сбоев GPS: только GPS, только одометрия и фильтр Калмана"""
    drive = load_drive(config, drive_id, download)
    vo_poses = load_or_run_vo(config, drive, drive_id)
    out_dir = Path(config["results_dir"]) / "gps" / drive_id
    return run_gps_experiment(drive.poses_imu, drive.timestamps, vo_poses, config,
                              out_dir=out_dir, label=f"заезд {drive_id}")


# детектор в одометрии

def drive_detections(config, drive, drive_id, weights, class_map=None):
    """детекции на всех кадрах заезда (сохранённые берутся из файла)"""
    det = config["detection"]
    cache = Path(config["results_dir"]) / "detections" / f"{drive_id}.json"
    if cache.exists():
        return detect_drive(drive, None, cache)
    # веса должны существовать (имя без папки — стандартная модель Ultralytics)
    if not Path(weights).exists() and "/" in str(weights):
        raise FileNotFoundError(f"Не найдены веса детектора: {weights}. Сначала обучите детектор.")
    detector = Detector(weights, conf=det["conf"], imgsz=det["imgsz"], class_map=class_map)
    return detect_drive(drive, detector, cache)


def run_vo_masking(config, drive_id, weights=None, class_map=None, download=True, max_frames=None):
    """одометрия без маски и с маской объектов"""
    drive = load_drive(config, drive_id, download)
    det = config["detection"]
    results = Path(config["results_dir"])
    weights = weights or det["weights"]

    # детекции на всех кадрах заезда
    frames = drive_detections(config, drive, drive_id, weights, class_map)

    # какая доля кадра закрыта маской и сколько объектов на кадре
    shape = drive.load_gray(0).shape
    n = len(drive) if max_frames is None else min(max_frames, len(drive))
    shares = []
    for i in range(0, n, 10):
        mask = detections_mask(shape, frames[i], det["mask_margin_px"])
        shares.append(np.mean(mask == 0))
    masked_share = float(np.mean(shares))
    objects_per_frame = float(np.mean([len(frames[i]["boxes"]) for i in range(n)]))

    # три кадра с рамками для отчёта
    for index in (n // 4, n // 2, 3 * n // 4):
        picture = draw_detections(drive.load_image(index), frames[index])
        cv2.imwrite(str(results / "detections" / f"{drive_id}_frame{index:04d}.jpg"), picture)

    # одометрия два раза: без маски и с маской
    def make_mask(i):
        return detections_mask(shape, frames[i], det["mask_margin_px"])

    vo_config = VOConfig.from_dict(config["vo"])
    reference = drive.poses_imu[:n]
    reports = {}
    for name, masks in (("без маски", None), ("с маской", make_mask)):
        result = visual_odometry(drive, vo_config, end=max_frames, masks=masks)
        report = trajectory_report(result.poses_imu, reference)
        report["step_status"] = result.status_counts()
        report["mean_inliers"] = round(float(np.mean([s["inliers"] for s in result.steps])), 1)
        reports[name] = report
        if masks is not None:
            out_dir = results / "vo_masked" / drive_id
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "poses_imu.npy", result.poses_imu)

    summary = {"drive": drive_id, "weights": str(weights), "masked_image_share": round(masked_share, 4),
               "objects_per_frame": round(objects_per_frame, 2), "variants": reports}
    save_json(results / "vo_masked" / drive_id / "comparison.json", summary)
    return summary


# единый конвейер

def run_full_pipeline(config, drive_id, scenario_name="outage_30", weights=None, download=True,
                      max_frames=None, video=True):
    """единый конвейер на заезде: от кадра камеры до оценки положения"""
    drive = load_drive(config, drive_id, download)
    det = config["detection"]

    # детекции: из сохранённого файла или запуском детектора
    cache = Path(config["results_dir"]) / "detections" / f"{drive_id}.json"
    detector = None
    if not cache.exists():
        detector = Detector(weights or det["weights"], conf=det["conf"], imgsz=det["imgsz"])
    detections = detect_drive(drive, detector, cache)

    # конвейер с выбранным сценарием сбоя GPS
    scenario = find_scenario(drive, scenario_name)
    out_dir = Path(config["results_dir"]) / "pipeline" / f"{drive_id}_{scenario_name}"
    return run_pipeline(drive, detections, config, scenario, out_dir, max_frames, video)


# оптимизация: до и после

def run_optimization(config, drive_id, download=True):
    """одометрия до и после оптимизации"""
    drive = load_drive(config, drive_id, download)
    out_dir = Path(config["results_dir"]) / "optimization"

    # одометрия без отдельной оценки поворота на малой скорости и с ней
    odometry = []
    trajectories = {"эталон (OXTS)": drive.positions}
    for title, enabled in (("до оптимизации", False), ("после оптимизации", True)):
        vo_config = VOConfig.from_dict(config["vo"])
        vo_config.use_rotation_only = enabled
        result = visual_odometry(drive, vo_config)
        trajectories[title] = result.positions
        report = trajectory_report(result.poses_imu, drive.poses_imu)
        odometry.append({"variant": title, "ate_rmse_m": report["ate_rmse_m"],
                         "rpe_rot_rmse_deg": report["rpe_rot_rmse_deg"],
                         "final_error_m": report["final_error_m"],
                         "step_status": result.status_counts()})

    # график «до и после»
    plot_trajectories(trajectories, title=f"Оптимизация одометрии, заезд {drive_id}",
                      save_path=out_dir / f"{drive_id}_odometry.png")
    plt.close("all")

    summary = {"drive": drive_id, "odometry": odometry}
    save_json(out_dir / f"{drive_id}.json", summary)
    return summary


# устойчивость к ошибке датчика скорости

def run_speed_test(config, drive_id, errors=(0.0, 0.01, 0.03), download=True):
    """влияние ошибки колёсного датчика скорости на одометрию и фильтр при потере GPS"""
    drive = load_drive(config, drive_id, download)
    out_dir = Path(config["results_dir"]) / "speed" / drive_id
    # самое долгое отключение GPS, которое помещается в заезд
    outages = [s for s in standard_scenarios(float(drive.timestamps[-1])) if s.name.startswith("outage")]
    scenario = outages[-1]

    rows = []
    for error in errors:
        # одометрия со скоростью от неточного датчика
        vo_config = dict(config["vo"], speed_scale_error=error, speed_noise_mps=0.1)
        result = visual_odometry(drive, vo_config)
        report = trajectory_report(result.poses_imu, drive.poses_imu)
        # фьюжн и одна одометрия при отключении GPS
        gps_rows = run_gps_experiment(drive.poses_imu, drive.timestamps, result.poses_imu, config,
                                      scenarios=[scenario])
        by_method = {row["method"]: row for row in gps_rows}
        rows.append({"speed_error_pct": round(error * 100, 1), "scenario": scenario.title,
                     "vo_ate_m": report["ate_rmse_m"], "vo_final_error_m": report["final_error_m"],
                     "vo_only_fault_max_m": by_method["vo_only"]["fault_max_m"],
                     "fusion_fault_max_m": by_method["fusion"]["fault_max_m"]})

    save_json(out_dir / "speed_test.json", {"drive": drive_id, "rows": rows})
    return rows


# скорость обработки кадра

def run_timing(config, drive_id, max_frames=300, device=None, weights=None, download=True):
    """замер времени обработки кадра по этапам и сравнение с частотой съёмки камеры"""
    drive = load_drive(config, drive_id, download)
    det = config["detection"]
    weights = weights or det["weights"]
    detector = Detector(weights, conf=det["conf"], imgsz=det["imgsz"], device=device)
    system = NavigationSystem(drive, config, find_scenario(drive, "nominal"))
    n = min(max_frames or len(drive), len(drive))

    # прогрев: первые запуски нейросети всегда медленнее
    for k in range(3):
        detector.detect([drive.load_image(k)])

    # кадры по одному, как при работе с камерой в реальном времени
    stages = ("reading", "detection", "vo", "fusion", "tracking")
    times = {name: [] for name in stages}
    totals = []
    for k in range(n):
        started = time.perf_counter()
        image = drive.load_image(k)
        loaded = time.perf_counter()
        detections = detector.detect([image])[0]
        detected = time.perf_counter()
        before = dict(system.stage_time)
        system.process_frame(k, image, detections)
        totals.append(time.perf_counter() - started)
        times["reading"].append(loaded - started)
        times["detection"].append(detected - loaded)
        for name in ("vo", "fusion", "tracking"):
            times[name].append(system.stage_time[name] - before[name])

    # среднее время этапов и сравнение с частотой камеры
    totals = np.array(totals)
    camera_hz = 1.0 / float(np.median(np.diff(drive.timestamps)))
    navigation = totals - np.array(times["detection"])
    summary = {
        "drive": drive_id,
        "device": device_name(device),
        "weights": Path(weights).name,
        "frames": n,
        "camera_hz": round(camera_hz, 1),
        "ms_per_frame": {name: round(float(np.mean(values)) * 1000, 1) for name, values in times.items()},
        "total_ms": round(float(totals.mean()) * 1000, 1),
        "total_p95_ms": round(float(np.percentile(totals, 95)) * 1000, 1),
        "fps": round(1.0 / float(totals.mean()), 1),
        "fps_without_detector": round(1.0 / float(navigation.mean()), 1),
        "real_time": bool(totals.mean() <= 1.0 / camera_hz),
    }
    kind = "cpu" if "процессор" in summary["device"] else "gpu"
    save_json(Path(config["results_dir"]) / "timing" / f"{drive_id}_{kind}.json", summary)
    return summary


def device_name(device):
    """название устройства, на котором работает детектор"""
    import torch

    if device != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"процессор (ядер: {os.cpu_count()})"


# командная строка

def print_gps_table(rows):
    """таблица результатов эксперимента с GPS"""
    print(f"{'Сценарий':<42}{'Способ':<20}{'RMSE':>8}{'Макс. при сбое':>16}{'В конце сбоя':>14}")
    for row in rows:
        fault_max = row["fault_max_m"] if row["fault_max_m"] is not None else "-"
        fault_end = row["fault_end_m"] if row["fault_end_m"] is not None else "-"
        print(f"{row['title']:<42}{row['method_title']:<20}{row['rmse_m']:>8}{fault_max:>16}{fault_end:>14}")


def make_parser():
    """команды и их параметры"""
    parser = argparse.ArgumentParser(description="Навигация ТС при неустойчивом GPS на основе компьютерного зрения")
    parser.add_argument("--config", default=None, help="путь к файлу настроек")
    commands = parser.add_subparsers(dest="command", required=True)

    # у всех команд, кроме dataset, есть номер заезда
        for name in ("reference", "vo", "vo-compare", "gps", "vo-mask", "run", "optimize", "speed", "timing"):
        command = commands.add_parser(name)
        command.add_argument("--drive", default="0016", help="номер заезда, например 0016")
        command.add_argument("--no-download", action="store_true", help="не скачивать данные")
        if name in ("vo", "vo-compare", "run", "timing"):
            command.add_argument("--max-frames", type=int, default=None, help="обработать только первые N кадров")
        if name == "vo":
            command.add_argument("--frontend", choices=["klt", "orb"], default=None)
            command.add_argument("--estimator", choices=["own", "opencv"], default=None)
        if name == "vo-mask":
            command.add_argument("--weights", default=None, help="файл весов детектора")
        if name == "run":
            command.add_argument("--scenario", default="outage_30", help="сценарий сбоя GPS")
            command.add_argument("--no-video", action="store_true", help="не записывать видео")
         if name == "timing":
            command.add_argument("--device", default=None, help="cpu - замер на процессоре")

    web = commands.add_parser("web")
    web.add_argument("--port", type=int, default=8000, help="порт веб-приложения")

    dataset = commands.add_parser("dataset")
    dataset.add_argument("--out", default="dataset_kitti_nav.zip", help="куда сохранить архив")
    return parser


def run_web(port=8000):
    """запуск веб-приложения"""
    import os
    import sys
    import webbrowser

    # Django-приложение лежит в папке webapp/
    webapp_dir = Path(__file__).resolve().parent / "webapp"
    sys.path.insert(0, str(webapp_dir))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "webapp.settings")
    import django
    from django.core.management import call_command

    django.setup()
    # база данных PostgreSQL и обученная модель из weights/
    call_command("create_db")
    call_command("migrate", verbosity=0)
    call_command("prepare_demo")
    # открываем браузер и запускаем сервер
    print(f"Приложение: http://127.0.0.1:{port}/")
    webbrowser.open(f"http://127.0.0.1:{port}/")
    call_command("runserver", f"127.0.0.1:{port}", use_reloader=False)


def main():
    import sys

    # без параметров запускается приложение для работы с моделью
    if len(sys.argv) == 1:
        run_web()
        return
    args = make_parser().parse_args()
    config = load_config(args.config)
    download = not getattr(args, "no_download", False)

    # выбор этапа по названию команды
    if args.command == "web":
        run_web(args.port)
        return
    if args.command == "reference":
        result = run_reference(config, args.drive, download)
    elif args.command == "vo":
        result = run_vo_experiment(config, args.drive, args.frontend, args.estimator, args.max_frames, download)
    elif args.command == "vo-compare":
        result = run_vo_comparison(config, args.drive, args.max_frames, download)
    elif args.command == "gps":
        print_gps_table(run_gps_denied(config, args.drive, download))
        result = None
    elif args.command == "vo-mask":
        result = run_vo_masking(config, args.drive, args.weights, download=download)
    elif args.command == "run":
        result = run_full_pipeline(config, args.drive, args.scenario, download=download,
                                   max_frames=args.max_frames, video=not args.no_video)
    elif args.command == "optimize":
        result = run_optimization(config, args.drive, download)
    elif args.command == "speed":
        result = run_speed_test(config, args.drive, download=download)
    elif args.command == "timing":
        result = run_timing(config, args.drive, args.max_frames or 300, args.device, download=download)
    else:  # dataset
        data = config["data"]
        for drive_id in data["drives"]:
            ensure_drive(data["root"], data["date"], drive_id)
        result = build_dataset_archive(data["root"], data["date"], data["drives"], data["camera"], args.out)

    # вывод результата на экран
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Результаты сохранены в папку {config['results_dir']}")


if __name__ == "__main__":
    main()
