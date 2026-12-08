# Автор: Тимохович В.С
# Тема ВКР: Разработка программных решений для навигации транспортных средств в условиях неустойчивого сигнала GPS на основе компьютерного зрения
"""детектор объектов: данные KITTI Object, применение и обучение модели YOLO"""

import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from navcore.kitti import download_file
from navcore.metrics import evaluate_detections, remap_labels


# подготовка KITTI Object 2D для обучения детектора

KITTI_OBJECT_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti"
IMAGES_ZIP = "data_object_image_2.zip"
LABELS_ZIP = "data_object_label_2.zip"

# шесть классов детектора
CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Cyclist", "Tram"]
# тип объекта в разметке KITTI -> класс проекта; None — область «не учитывать»
KITTI_TO_CLASS = {
    "Car": "Car",
    "Van": "Van",
    "Truck": "Truck",
    "Tram": "Tram",
    "Pedestrian": "Pedestrian",
    "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
    "Misc": None,
    "DontCare": None,
}

# общие группы для сравнения с моделью COCO: у неё другие классы (нет Van, Cyclist)
GROUPS = ["vehicle", "pedestrian"]
CLASS_TO_GROUP = {
    "Car": "vehicle",
    "Van": "vehicle",
    "Truck": "vehicle",
    "Pedestrian": "pedestrian",
    "Cyclist": None,
    "Tram": None,
}  # None — «не учитывать» при сравнении
COCO_TO_GROUP = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "person": "pedestrian"}


def parse_kitti_label(path):
    """читает файл разметки KITTI: список {'type', 'box': [x1, y1, x2, y2]}"""
    objects = []
    # одна строка — один объект
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 8:
            continue
        # тип объекта и рамка: левый, верхний, правый, нижний край
        objects.append({"type": parts[0], "box": [float(v) for v in parts[4:8]]})
    return objects


def to_yolo_lines(objects, width, height):
    """строки разметки YOLO: 'класс cx cy w h' в долях размера кадра"""
    lines = []
    for obj in objects:
        # тип объекта KITTI -> класс проекта; лишние типы пропускаются
        name = KITTI_TO_CLASS.get(obj["type"])
        if name is None:
            continue
        x1, y1, x2, y2 = obj["box"]
        # рамка обрезается по границам кадра
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        # формат YOLO: класс, центр и размер рамки в долях кадра
        lines.append(
            f"{CLASSES.index(name)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def split_ids(ids, val_fraction=0.15, seed=0):
    """случайное воспроизводимое разбиение на обучающую и проверочную выборки"""
    # случайный порядок кадров
    order = np.random.default_rng(seed).permutation(len(ids))
    # первые n_val кадров случайного порядка — проверочная выборка
    n_val = int(round(len(ids) * val_fraction))
    val = sorted(ids[i] for i in order[:n_val])
    train = sorted(ids[i] for i in order[n_val:])
    return train, val


def download_kitti_object(raw_root, verbose=True):
    """скачивает KITTI Object 2D (около 12,6 ГБ) и распаковывает обучающую часть"""
    raw_root = Path(raw_root)
    marker = raw_root / ".complete"
    if marker.exists():
        return raw_root
    # разметка и кадры скачиваются и распаковываются по очереди
    for archive_name, prefix in ((LABELS_ZIP, "training/label_2/"), (IMAGES_ZIP, "training/image_2/")):
        archive = download_file(f"{KITTI_OBJECT_URL}/{archive_name}", raw_root / archive_name, verbose)
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.startswith(prefix)]
            if verbose:
                print(f"  распаковка {len(members)} файлов из {archive_name}...")
            zf.extractall(raw_root, members)
        archive.unlink()
    marker.write_text("ok")
    return raw_root


def convert_frame(image_id, image_dir, label_dir, out_root, split, jpeg_quality):
    """один кадр KITTI - JPEG и разметка YOLO. Возвращает (строки разметки, полную разметку в пикселях)"""
    # чтение кадра и его разметки
    image = cv2.imread(str(image_dir / f"{image_id}.png"), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Не удалось прочитать кадр {image_id}")
    height, width = image.shape[:2]
    objects = parse_kitti_label(label_dir / f"{image_id}.txt")
    # кадр сохраняется в JPEG
    cv2.imwrite(str(out_root / "images" / split / f"{image_id}.jpg"), image,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    # разметка в формате YOLO
    lines = to_yolo_lines(objects, width, height)
    (out_root / "labels" / split / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    # полная разметка в пикселях: нужные классы и области «не учитывать»
    annotation = {
        "width": width,
        "height": height,
        "boxes": [o["box"] for o in objects if KITTI_TO_CLASS.get(o["type"])],
        "labels": [KITTI_TO_CLASS[o["type"]] for o in objects if KITTI_TO_CLASS.get(o["type"])],
        "ignore": [o["box"] for o in objects if KITTI_TO_CLASS.get(o["type"], None) is None],
    }
    return lines, annotation


def write_dataset_yaml(out_root):
    """файл с описанием набора данных для обучения"""
    yaml_text = (
        "# Набор данных проекта для детектора: KITTI Object 2D в формате YOLO\n"
        f"path: {out_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )
    (out_root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")


def prepare_yolo_dataset(
    raw_root, out_root, val_fraction=0.15, seed=0, jpeg_quality=92, verbose=True
):
    """преобразует KITTI Object в набор данных YOLO. Возвращает сводку. raw_root - папка с training/image_2 и training/label_2; out_root - куда записать images/, labels/, dataset.yaml, val_annotations.json"""
    raw_root, out_root = Path(raw_root), Path(out_root)
    # папки с кадрами и разметкой
    image_dir, label_dir = raw_root / "training" / "image_2", raw_root / "training" / "label_2"
    # номера кадров, у которых есть разметка
    ids = sorted(p.stem for p in image_dir.glob("*.png") if (label_dir / f"{p.stem}.txt").exists())
    if not ids:
        raise FileNotFoundError(f"Не найдены кадры с разметкой в {raw_root}")
    # разбиение на обучающую и проверочную выборки
    train_ids, val_ids = split_ids(ids, val_fraction, seed)

    # счётчики объектов по классам
    counts = {split: dict.fromkeys(CLASSES, 0) for split in ("train", "val")}
    val_annotations = {}
    # обучающая и проверочная выборки обрабатываются одинаково
    for split, split_ids_ in (("train", train_ids), ("val", val_ids)):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for number, image_id in enumerate(split_ids_):
            lines, annotation = convert_frame(image_id, image_dir, label_dir, out_root, split, jpeg_quality)
            # подсчёт объектов по классам
            for line in lines:
                counts[split][CLASSES[int(line.split()[0])]] += 1
            # для проверочной выборки сохраняется полная разметка в пикселях
            if split == "val":
                val_annotations[image_id] = annotation
            if verbose and (number + 1) % 1000 == 0:
                print(f"  {split}: {number + 1} / {len(split_ids_)}")

    # описание набора данных и разметка проверочной выборки
    write_dataset_yaml(out_root)
    (out_root / "val_annotations.json").write_text(json.dumps(val_annotations), encoding="utf-8")
    summary = {
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "objects": counts,
        "classes": CLASSES,
        "val_fraction": val_fraction,
        "seed": seed,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


README_TEXT = """Набор данных детектора проекта: KITTI Object 2D в формате YOLO (кадры JPEG, разметка «класс cx cy w h»).

Источник: KITTI Vision Benchmark Suite, https://www.cvlibs.net/datasets/kitti/eval_object.php
Авторы: Geiger A., Lenz P., Urtasun R.
Лицензия: CC BY-NC-SA 3.0 (только некоммерческое использование, с указанием авторов).

Состав: images/ и labels/ (train, val), dataset.yaml, val_annotations.json, summary.json
"""


def pack_yolo_dataset(out_root, archive_path):
    """упаковывает подготовленный набор в один архив (файл датасета детектора)"""
    out_root, archive_path = Path(out_root), Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_name(archive_path.name + ".part")
    # все файлы подготовленного набора
    files = sorted(p for p in out_root.rglob("*") if p.is_file() and p.name != "DATASET_README.txt")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("DATASET_README.txt", README_TEXT)
        for file in files:
            zf.write(file, file.relative_to(out_root).as_posix())
    temporary.replace(archive_path)
    return {
        "path": str(archive_path),
        "size_mb": round(archive_path.stat().st_size / 1e6, 1),
        "files": len(files) + 1,
    }


def restore_yolo_dataset(archive_path, out_root):
    """распаковывает архив набора и исправляет путь в dataset.yaml под новое место"""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(out_root)
    yaml_path = out_root / "dataset.yaml"
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    # путь в dataset.yaml исправляется под новое место
    lines = [f"path: {out_root.resolve().as_posix()}" if line.startswith("path:") else line for line in lines]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


# детектор объектов дорожной сцены (обёртка над моделью YOLO из Ultralytics)

class Detector:
    def __init__(self, weights, conf=0.25, imgsz=960, class_map=None, device=None):
        """weights — файл весов; class_map — перевод названий классов модели в названия проекта (классы, которых нет в словаре, отбрасываются)"""
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz
        self.class_map = class_map
        self.device = device
        self.names = self.model.names

    def detect(self, images):
        """детекция на списке кадров (BGR-массивы или пути к файлам)"""
        # запуск нейросети
        results = self.model.predict(
            images,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        output = []
        for result in results:
            # рамки, уверенность и названия классов
            boxes = result.boxes.xyxy.cpu().numpy().astype(float)
            scores = result.boxes.conf.cpu().numpy().astype(float)
            labels = [self.names[int(c)] for c in result.boxes.cls.cpu().numpy()]
            # перевод названий классов модели в названия проекта
            if self.class_map is not None:
                keep = [i for i, label in enumerate(labels) if self.class_map.get(label)]
                boxes, scores = boxes[keep], scores[keep]
                labels = [self.class_map[labels[i]] for i in keep]
            output.append(
                {"boxes": boxes.round(1).tolist(), "scores": scores.round(4).tolist(), "labels": labels}
            )
        return output

    def detect_many(self, images, batch=16, progress=None):
        """детекция пакетами (чтобы не переполнить память видеокарты)"""
        output = []
        # кадры обрабатываются порциями, чтобы хватило памяти видеокарты
        for start in range(0, len(images), batch):
            output.extend(self.detect(images[start : start + batch]))
            if progress:
                progress(min(start + batch, len(images)), len(images))
        return output


def detect_drive(drive, detector, cache_path=None, batch=16, progress=None):
    """детекции на всех кадрах заезда, результат сохраняется и переиспользуется. Сохранённый файл нужен одометрии (маскирование), трекеру и веб-приложению: нейросеть запускается один раз на заезд"""
    # если детекции заезда уже сохранены, нейросеть не запускается
    if cache_path is not None and Path(cache_path).exists():
        cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        if len(cached["frames"]) == len(drive):
            return cached["frames"]
    if detector is None:
        raise ValueError("Сохранённых детекций для заезда нет, а детектор не задан")
    frames = detector.detect_many([str(p) for p in drive.image_paths], batch=batch, progress=progress)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"drive": drive.name, "frames": frames}), encoding="utf-8")
    return frames


def detections_mask(shape, detections, margin=8, min_score=0.25):
    """маска кадра для одометрии: 0 внутри рамок объектов, 255 - остальное. Рамки расширяются на margin пикселей: края объектов дают ненадёжные точки"""
    height, width = shape[:2]
    # сначала весь кадр разрешён
    mask = np.full((height, width), 255, dtype=np.uint8)
    for box, score in zip(detections["boxes"], detections["scores"]):
        if score < min_score:
            continue
        x1, y1, x2, y2 = box
        x1, y1 = max(int(x1) - margin, 0), max(int(y1) - margin, 0)
        x2, y2 = min(int(np.ceil(x2)) + margin, width), min(int(np.ceil(y2)) + margin, height)
        # область рамки (с запасом) запрещается
        mask[y1:y2, x1:x2] = 0
    return mask


# дообучение детектора YOLO и оценка его качества

def read_training_log(run_dir):
    """читает results.csv, который Ultralytics ведёт во время обучения"""
    path = Path(run_dir) / "results.csv"
    if not path.exists():
        return []
    # журнал обучения - таблица CSV, одна строка на эпоху
    with open(path, newline="") as file:
        return [
            {key.strip(): float(value) for key, value in row.items() if value.strip()}
            for row in csv.DictReader(file)
        ]


def is_training_finished(checkpoint):
    """ По окончании обучения Ultralytics удаляет из файла состояние оптимизатора и записывает номер эпохи -1"""
    import torch

    # читаем контрольную точку
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    return state.get("epoch", -1) == -1 or state.get("optimizer") is None


def train_detector(
    data_yaml,
    runs_dir,
    name="kitti_yolo11s",
    base_weights="yolo11s.pt",
    epochs=30,
    imgsz=960,
    batch=8,
    patience=8,
    device=None,
    workers=2,
    seed=0,
    fraction=1.0,
    lr0=None,
):
    """обучает (или продолжает обучать) детектор. Возвращает сводку. runs_dir/name - папка запуска: weights/last.pt (последняя эпоха), weights/best.pt (лучшая по проверочной выборке), results.csv, графики. lr0 — начальная скорость обучения (меньше обычной при дообучении готовой модели)"""
    from ultralytics import YOLO

    # папка этого обучения: веса, журнал, графики
    run_dir = Path(runs_dir) / name
    last = run_dir / "weights" / "last.pt"
    done = len(read_training_log(run_dir))

    # три случая: обучение уже закончено, оборвалось или ещё не начиналось
    if last.exists() and is_training_finished(last):
        # обучение уже завершено в прошлой сессии - повторно не запускаем
        status = "already_finished"
    elif last.exists():
        # сессия оборвалась, продолжаем с последней сохранённой эпохи
        YOLO(str(last)).train(resume=True)
        status = "resumed"
    else:
        # при дообучении: оптимизатор AdamW (как в версии 1) с меньшей скоростью, без разогрева
        extra = {"optimizer": "AdamW", "lr0": lr0, "warmup_epochs": 0} if lr0 else {}
        # новое обучение из исходных весов (COCO или прошлая версия модели)
        YOLO(base_weights).train(
            data=str(data_yaml),
            project=str(runs_dir),
            name=name,
            exist_ok=True,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=device,
            workers=workers,
            seed=seed,
            plots=True,
            fraction=fraction,
            **extra,
        )
        status = "trained"
    # сводка по итогам
    log = read_training_log(run_dir)
    return {
        "status": status,
        "run_dir": str(run_dir),
        "best_weights": str(run_dir / "weights" / "best.pt"),
        "epochs_done": len(log),
        "epochs_before": done,
        "last_epoch": log[-1] if log else {},
    }


def validate_with_ultralytics(weights, data_yaml, imgsz=960, batch=8, device=None):
    """стандартная оценка Ultralytics на проверочной выборке (для сверки)"""
    from ultralytics import YOLO

    # стандартная проверка библиотеки на проверочной выборке
    metrics = YOLO(str(weights)).val(
        data=str(data_yaml), imgsz=imgsz, batch=batch, device=device, plots=False, verbose=False
    )
    names = metrics.names
    per_class = {
        names[int(index)]: round(float(ap), 4)
        for index, ap in zip(metrics.box.ap_class_index, metrics.box.ap50)
    }
    return {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "AP50_per_class": per_class,
    }


def load_val_ground_truth(dataset_root):
    """пути к кадрам проверочной выборки и их полная разметка"""
    dataset_root = Path(dataset_root)
    annotations = json.loads((dataset_root / "val_annotations.json").read_text(encoding="utf-8"))
    ids = sorted(annotations)
    images = [str(dataset_root / "images" / "val" / f"{image_id}.jpg") for image_id in ids]
    return images, [annotations[image_id] for image_id in ids]


def evaluate_models(
    dataset_root,
    finetuned_weights,
    baseline_weights="yolo11s.pt",
    imgsz=960,
    batch=16,
    device=None,
    predictions_conf=0.01,
):
    """сравнение дообученной модели с исходной (COCO) собственными метриками. 1. Дообученная модель оценивается по шести классам проекта. 2. Обе модели сравниваются по укрупнённым группам (транспорт, пешеход), потому что у модели COCO другой набор классов"""
    # кадры проверочной выборки и их разметка
    images, ground_truth = load_val_ground_truth(dataset_root)

    # дообученная модель: оценка по шести классам
    finetuned = Detector(finetuned_weights, conf=predictions_conf, imgsz=imgsz, device=device)
    finetuned_predictions = finetuned.detect_many(images, batch=batch)
    by_class = evaluate_detections(ground_truth, finetuned_predictions, CLASSES)

    # обе модели: оценка по общим группам «транспорт» и «пешеход»
    group_truth = remap_labels(ground_truth, CLASS_TO_GROUP, to_ignore=True)
    finetuned_groups = evaluate_detections(
        group_truth, remap_labels(finetuned_predictions, CLASS_TO_GROUP), GROUPS
    )

    baseline = Detector(
        baseline_weights, conf=predictions_conf, imgsz=imgsz, class_map=COCO_TO_GROUP, device=device
    )
    baseline_groups = evaluate_detections(group_truth, baseline.detect_many(images, batch=batch), GROUPS)

    return {
        "val_images": len(images),
        "finetuned_by_class": by_class,
        "groups": {"baseline_coco": baseline_groups, "finetuned": finetuned_groups},
    }


def calculate_map50(dataset_root, weights, imgsz=960, batch=16, device=None):
    """mAP@0.5 модели по шести классам — собственным расчётом метрик"""
    # кадры проверочной выборки и их разметка
    images, ground_truth = load_val_ground_truth(dataset_root)
    # детекции с низким порогом для построения кривой Precision-Recall
    detector = Detector(weights, conf=0.01, imgsz=imgsz, device=device)
    predictions = detector.detect_many(images, batch=batch)
    return evaluate_detections(ground_truth, predictions, CLASSES)


def register_weights(best_weights, target, info):
    """копирует лучшие веса в папку проекта и кладёт рядом описание модели (JSON)"""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, target)
    target.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
