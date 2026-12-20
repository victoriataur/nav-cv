"""связь веб-приложения с модулями navcore: запуск обработки и сохранение результатов"""
import json
import shutil
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.utils import timezone

from navcore.config import load_config
from navcore.detection import CLASSES, Detector, load_val_ground_truth, train_detector
from navcore.fusion import gps_only_track, run_gps_experiment
from navcore.gps import GpsFault, GpsScenario, simulate_gps
from navcore.kitti import (KittiRawDrive, latlon_to_mercator, mercator_scale, mercator_to_latlon,
                           restore_dataset_archive)
from navcore.metrics import evaluate_detections
from navcore.odometry import visual_odometry, VOConfig
from navcore.pipeline import run_pipeline
from navcore.plots import COLORS, draw_detections
from navcore.tracker import Tracker

from .models import Experiment, ModelVersion

# загруженные детекторы хранятся в памяти, чтобы не читать веса при каждом запросе
_detectors = {}


def project_config():
    """настройки проекта с путями веб-приложения"""
    config = load_config()
    config["data"]["root"] = str(settings.NAV_DATA_ROOT)
    return config


def available_drives():
    """номера заездов KITTI, которые есть на этом компьютере"""
    drives = []
    # заезд — папка вида <дата>_drive_<номер>_sync
    for folder in sorted(Path(settings.NAV_DATA_ROOT).glob("*/*_drive_*_sync")):
        drives.append(folder.name.split("_drive_")[1].split("_")[0])
    return drives


def connect_dataset(archive_path):
    """распаковывает файл датасета в папку данных. Возвращает список заездов"""
    return restore_dataset_archive(archive_path, settings.NAV_DATA_ROOT)


def get_detector(model_version, conf=0.25):
    """детектор для версии модели (создаётся один раз)"""
    # загружаем веса один раз и запоминаем
    key = (model_version.id, conf)
    if key not in _detectors:
        _detectors[key] = Detector(model_version.weights.path, conf=conf)
    return _detectors[key]


def run_detection(detection):
    """применяет модель к загруженному изображению и сохраняет картинку с рамками"""
    # чтение изображения
    image = cv2.imread(detection.image.path)
    if image is None:
        raise ValueError("Файл не является изображением")
    # детекция
    found = get_detector(detection.model_version).detect([image])[0]
    # картинка с рамками
    out_dir = Path(settings.MEDIA_ROOT) / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"detection_{detection.id}.jpg"
    cv2.imwrite(str(out_dir / name), draw_detections(image, found))
    # список объектов для таблицы
    objects = [
        {"label": label, "score": round(score, 3), "box": [round(v) for v in box]}
        for box, score, label in zip(found["boxes"], found["scores"], found["labels"])
    ]
    detection.result_image = f"detections/{name}"
    detection.objects_json = json.dumps(objects, ensure_ascii=False)
    detection.save()


def make_scenario(name, duration):
    """сценарий сбоя GPS, подогнанный под длительность выбранного отрезка"""
    # сбой занимает середину выбранного отрезка заезда
    start, end = 0.3 * duration, 0.7 * duration
    if name == "outage":
        return GpsScenario("outage", "Отключение GPS", [GpsFault("outage", start, end)])
    if name == "jump":
        return GpsScenario("jump", "Скачок координат", [GpsFault("jump", start, start + 0.15 * duration)])
    if name == "noise":
        return GpsScenario("noise", "Повышенный шум", [GpsFault("noise", start, end, sigma=8.0)])
    return GpsScenario("nominal", "GPS исправен")


def experiment_dir(experiment):
    """папка результатов эксперимента внутри media/"""
    folder = Path(settings.MEDIA_ROOT) / "experiments" / str(experiment.id)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def media_path(path):
    """путь к файлу относительно media/ (для ссылок на странице)"""
    return Path(path).relative_to(settings.MEDIA_ROOT).as_posix()


def gps_task(experiment):
    """навигация при сбоях GPS на отрезке заезда: три способа, четыре сценария"""
    params = experiment.params()
    config = project_config()
    # шум GPS из формы
    config["gps"]["sigma_m"] = params["sigma"]
    drive = KittiRawDrive(config["data"]["root"], config["data"]["date"], params["drive"], config["data"]["camera"])
    n = min(params["max_frames"], len(drive))

    # визуальная одометрия на выбранных кадрах
    odometry = visual_odometry(drive, VOConfig.from_dict(config["vo"]), end=n)

    # сценарии сбоев и сравнение способов
    duration = float(drive.timestamps[n - 1])
    scenarios = [make_scenario(name, duration) for name in ("nominal", "outage", "jump", "noise")]
    out_dir = experiment_dir(experiment)
    rows = run_gps_experiment(
        drive.poses_imu[:n], drive.timestamps[:n], odometry.poses_imu, config,
        out_dir=out_dir, scenarios=scenarios, label=f"заезд {params['drive']}",
    )
    # пути к графикам для страницы
    images = [media_path(out_dir / f"{scenario.name}.png") for scenario in scenarios]
    return {"rows": rows, "images": images, "frames": n}


def pipeline_task(experiment):
    """единый конвейер на отрезке заезда с выбранной версией модели"""
    params = experiment.params()
    config = project_config()
    drive = KittiRawDrive(config["data"]["root"], config["data"]["date"], params["drive"], config["data"]["camera"])
    n = min(params["max_frames"], len(drive))

    # детекции на выбранных кадрах
    detector = get_detector(ModelVersion.objects.get(id=params["model_version"]))
    detections = detector.detect_many([str(path) for path in drive.image_paths[:n]], batch=4)

    # конвейер: одометрия, фильтр Калмана, детектор и трекер
    scenario = make_scenario(params["scenario"], float(drive.timestamps[n - 1]))
    out_dir = experiment_dir(experiment)
    summary = run_pipeline(drive, detections, config, scenario, out_dir=out_dir, max_frames=n)

    # рамки объектов по кадрам нужны странице «Навигатор»
    (out_dir / "detections.json").write_text(json.dumps(detections), encoding="utf-8")

    images = [media_path(path) for path in sorted(out_dir.glob("frame_*.jpg"))]
    return {"summary": summary, "images": images, "video": media_path(out_dir / "pipeline.mp4")}


def train_task(experiment):
    """обучение детектора из веб-приложения и регистрация новой версии модели"""
    params = experiment.params()
    data_yaml = Path(settings.DETECTOR_DATA_ROOT) / "dataset.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Нет набора данных детектора: {data_yaml}")

    # обучение (на компьютере без видеокарты — только с малыми параметрами)
    runs_dir = Path(settings.MEDIA_ROOT) / "runs"
    training = train_detector(
        data_yaml, runs_dir, name=f"web_{experiment.id}", base_weights=params["base_weights"],
        epochs=params["epochs"], imgsz=params["imgsz"], batch=4, workers=0, fraction=params["fraction"],
    )

    # новая версия модели с показателями последней эпохи
    models_dir = Path(settings.MEDIA_ROOT) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / f"web_{experiment.id}.pt"
    shutil.copy2(training["best_weights"], target)
    last = training["last_epoch"]
    version = ModelVersion.objects.create(
        name=params["name"], weights=f"models/{target.name}",
        description=f"Обучена в приложении: {params['base_weights']}, доля данных {params['fraction']}",
        epochs=training["epochs_done"], precision=last.get("metrics/precision(B)"),
        recall=last.get("metrics/recall(B)"), map50=last.get("metrics/mAP50(B)"),
        map50_95=last.get("metrics/mAP50-95(B)"),
    )
    return {"training": training, "model_version": version.id}


def evaluate_task(experiment):
    """оценка версии модели собственным расчётом метрик на части проверочной выборки"""
    params = experiment.params()
    version = ModelVersion.objects.get(id=params["model_version"])

    # кадры проверочной выборки и их разметка
    images, ground_truth = load_val_ground_truth(settings.DETECTOR_DATA_ROOT)
    images, ground_truth = images[: params["images"]], ground_truth[: params["images"]]

    # детекции с низким порогом (нужны для построения кривой Precision-Recall)
    predictions = get_detector(version, conf=0.01).detect_many(images, batch=4)

    # метрики
    metrics = evaluate_detections(ground_truth, predictions, CLASSES)
    version.app_map50 = metrics["mAP"]
    version.eval_images = len(images)
    version.save()
    return {"metrics": metrics, "images_used": len(images), "model": version.name}


def draw_tracks(frame, tracks):
    """рамки объектов с номерами на копии кадра"""
    canvas = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box())
        color = COLORS.get(track.label, (255, 255, 255))[::-1]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"#{track.id} {track.label}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return canvas


def video_summary(frames, fps, counts, labels):
    """сводка по видео: сколько объектов и каких классов"""
    per_class = {}
    for label in labels.values():
        per_class[label] = per_class.get(label, 0) + 1
    return {"frames": frames, "fps": round(fps, 1), "tracks_total": len(labels),
            "objects_per_frame": round(float(np.mean(counts)), 2), "tracks_by_class": per_class}


def video_task(experiment):
    """загруженное видео: поиск объектов детектором и слежение за ними трекером"""
    params = experiment.params()
    detector = get_detector(ModelVersion.objects.get(id=params["model_version"]))
    out_dir = experiment_dir(experiment)

    # открываем видео
    video = cv2.VideoCapture(params["video_path"])
    if not video.isOpened():
        raise ValueError("Не удалось открыть видео. Подойдут файлы mp4, avi, mov.")
    fps = video.get(cv2.CAP_PROP_FPS) or 10.0

    tracker = Tracker()
    writer = None
    counts, labels = [], {}
    saved = []
    frame_number = 0
    # обработка кадр за кадром
    while frame_number < params["max_frames"]:
        ok, frame = video.read()
        if not ok:
            break  # видео закончилось
        # объекты на кадре и их слежение между кадрами
        found = detector.detect([frame])[0]
        tracks = tracker.update(found)
        counts.append(len(tracks))
        for track in tracks:
            labels[track.id] = track.label
        # рамки с номерами объектов
        canvas = draw_tracks(frame, tracks)
        # запись кадра в выходное видео
        if writer is None:
            height, width = canvas.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
        writer.write(canvas)
        # каждый 50-й кадр сохраняется картинкой для страницы
        if frame_number % 50 == 0 and len(saved) < 4:
            name = out_dir / f"frame_{frame_number:04d}.jpg"
            cv2.imwrite(str(name), canvas)
            saved.append(media_path(name))
        frame_number += 1
    video.release()
    if writer is None:
        raise ValueError("В видео нет ни одного кадра")
    writer.release()

    # сводка
    summary = video_summary(frame_number, fps, counts, labels)
    return {"summary": summary, "images": saved, "video": media_path(out_dir / "video.mp4")}


# вид запуска -> функция, которая его выполняет
TASKS = {"video": video_task, "gps": gps_task, "pipeline": pipeline_task, "train": train_task, "evaluate": evaluate_task}


def clean(value):
    """заменяет числа NumPy и NaN на обычные значения, которые можно сохранить в JSON"""
    # словари и списки обрабатываются поэлементно
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run_experiment(experiment_id):
    """выполняет эксперимент и записывает результат или ошибку в базу"""
    experiment = Experiment.objects.get(id=experiment_id)
    # отметка о начале расчёта
    experiment.status = "running"
    experiment.save()
    try:
        # выполнение и сохранение результата
        result = TASKS[experiment.kind](experiment)
        experiment.result_json = json.dumps(clean(result), ensure_ascii=False)
        experiment.status = "done"
    except Exception:
        # ошибка показывается на странице эксперимента
        experiment.log = traceback.format_exc()
        experiment.status = "failed"
    # время окончания
    experiment.finished = timezone.now()
    experiment.save()


def start_experiment(kind, title, params, background=True):
    """создаёт запись об эксперименте и запускает его в отдельном потоке. Отдельный поток нужен, чтобы страница не «зависала» на время расчёта"""
    experiment = Experiment.objects.create(
        kind=kind, title=title, params_json=json.dumps(params, ensure_ascii=False)
    )
    if background:
        # запуск в отдельном потоке
        threading.Thread(target=run_experiment, args=(experiment.id,), daemon=True).start()
    else:
        run_experiment(experiment.id)
    return experiment


# страница «Навигатор»: просмотр поездки на карте

# заезды хранятся в памяти
_drives = {}


def get_drive(drive_id):
    """заезд KITTI по номеру (читается один раз)"""
    data = project_config()["data"]
    key = (str(settings.NAV_DATA_ROOT), drive_id)
    if key not in _drives:
        _drives[key] = KittiRawDrive(data["root"], data["date"], drive_id, data["camera"])
    return _drives[key]


def has_navigator(experiment):
    """можно ли показать поездку, готовый эксперимент «Единый конвейер» с журналом кадров"""
    folder = Path(settings.MEDIA_ROOT) / "experiments" / str(experiment.id)
    return experiment.kind == "pipeline" and experiment.status == "done" and (folder / "frames.json").exists()


def navigator_data(experiment):
    """траектории в широте и долготе и состояние системы на каждом кадре"""
    params = experiment.params()
    config = project_config()
    frames = json.loads((experiment_dir(experiment) / "frames.json").read_text(encoding="utf-8"))
    drive = get_drive(params["drive"])
    n = len(frames)

    # измерения GPS и положение только по GPS, тот же сценарий и тот же шум, что в эксперименте
    reference = drive.poses_imu[:, :2, 3]
    scenario = make_scenario(params["scenario"], float(drive.timestamps[n - 1]))
    gps = simulate_gps(reference, drive.timestamps, scenario, sigma=config["gps"]["sigma_m"],
                       rate_hz=config["gps"]["rate_hz"], seed=0)
    gps_only = gps_only_track(gps, drive.timestamps)[:n]
    estimate = np.array([[r["x"], r["y"]] for r in frames])

    # широта и долгота (начало координат в первом кадре заезда)
    lat0, lon0 = float(drive.oxts["lat"][0]), float(drive.oxts["lon"][0])
    scale = mercator_scale(lat0)
    x0, y0 = latlon_to_mercator(lat0, lon0, scale)

    def to_latlon(xy):
        lat, lon = mercator_to_latlon(xy[:, 0] + x0, xy[:, 1] + y0, scale)
        return np.round(np.stack([lat, lon], axis=1), 7).tolist()

    measured = np.flatnonzero(gps.valid[:n])
    return {
        "frames": n,
        "drive": params["drive"],
        "scenario": scenario.title,
        "reference": to_latlon(reference[:n]),
        "estimate": to_latlon(estimate),
        "gps_only": to_latlon(gps_only),
        "gps_points": to_latlon(gps.xy[measured]),
        "gps_frames": measured.tolist(),
        "time": [r["time"] for r in frames],
        "error": [r["error_m"] for r in frames],
        "gps_only_error": np.round(np.linalg.norm(gps_only - reference[:n], axis=1), 2).tolist(),
        "status": [r["gps"] for r in frames],
        "objects": [r["objects"] for r in frames],
    }


def navigator_frame(experiment, index):
    """кадр камеры с рамками объектов в формате JPEG"""
    drive = get_drive(experiment.params()["drive"])
    image = drive.load_image(index)
    path = experiment_dir(experiment) / "detections.json"
    if path.exists():
        detections = json.loads(path.read_text(encoding="utf-8"))
        if index < len(detections):
            image = draw_detections(image, detections[index])
    # уменьшенный кадр, чтобы просмотр шёл без задержек
    height, width = image.shape[:2]
    if width > 800:
        image = cv2.resize(image, (800, round(height * 800 / width)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return data.tobytes()
