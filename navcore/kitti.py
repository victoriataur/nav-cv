import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np 


KITTI_RAW_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"

DEFAULT_PARTS = ("image_02", "image_03", "oxts")

CALIB_FILES = (
    "calib_cam_to_cam.txt",
    "calib_imu_to_velo.txt",
    "calib_velo_to_cam.txt",
)


def download_file(url, dst, verbose=True):
    """загружает файл и сохраняет его в указанной директории"""
    dst = Path(dst)

    if dst.exists():
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Загрузка: {dst.name}")

    part = dst.with_name(dst.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.rename(dst)

    return dst


def ensure_calibration(data_root, date, verbose=True):
    """проверяет наличие калибровочных файлов и загружает архив при необходимости"""
    data_root = Path(data_root)
    date_dir = data_root / date

    if all((date_dir / name).exists() for name in CALIB_FILES):
        return date_dir

    archive = download_file(
        f"{KITTI_RAW_URL}/{date}_calib.zip",
        data_root / f"{date}_calib.zip",
        verbose,
    )

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_root)

    archive.unlink()

    return date_dir


def ensure_drive(data_root, date, drive, parts=DEFAULT_PARTS, keep_archive=False, verbose=True):
    """скачивает и распаковывает заезд, и возвращает его папку"""
    data_root = Path(data_root)
    name = f"{date}_drive_{drive}_sync"
    drive_dir = data_root / date / name
    marker = drive_dir / ".complete"

    ensure_calibration(data_root, date, verbose)

    if marker.exists():
        return drive_dir

    archive = download_file(
        f"{KITTI_RAW_URL}/{date}_drive_{drive}/{name}.zip",
        data_root / f"{name}.zip",
        verbose,
    )

    # из архива распаковываются только нужные папки
    prefixes = tuple(f"{date}/{name}/{part}/" for part in parts)

    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.startswith(prefixes)]
        if not members:
            raise IOError(f"В архиве {archive} не найдены папки {parts}")
        if verbose:
            print(f"Распаковка: {len(members)} файлов")
        zf.extractall(data_root, members)

    # отметка, что заезд распакован полностью
    marker.write_text("ok")

    # архив больше не нужен
    if not keep_archive:
        archive.unlink()

    return drive_dir


#чтение данных OXTS (GPS/IMU) из KITTI raw и перевод в локальные координаты 

EARTH_RADIUS_M = 6378137.0

# 30 величин в файле OXTS по порядку
OXTS_FIELDS = (
    "lat",
    "lon",
    "alt",
    "roll",
    "pitch",
    "yaw",
    "vn",
    "ve",
    "vf",
    "vl",
    "vu",
    "ax",
    "ay",
    "az",
    "af",
    "al",
    "au",
    "wx",
    "wy",
    "wz",
    "wf",
    "wl",
    "wu",
    "pos_accuracy",
    "vel_accuracy",
    "navstat",
    "numsats",
    "posmode",
    "velmode",
    "orimode",
)


class OxtsData:
    """измерения OXTS для всех кадров заезда."""

    def __init__(self, values, timestamps):
        self.values = values     # столбцы в порядке OXTS_FIELDS
        self.timestamps = timestamps   # секунды от первого измерения

    def __len__(self):
        return self.values.shape[0]

    def __getitem__(self, field):
      
        return self.values[:, OXTS_FIELDS.index(field)]


def read_timestamps(path):
    """читает timestamps.txt KITTI и возвращает секунды от первой метки"""

    # время каждого кадра в секундах
    seconds = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        # дата и время до секунд разбираются отдельно от дробной части
        head, _, frac = line.partition(".")
        base = datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
        seconds.append(base.timestamp() + (float("0." + frac) if frac else 0.0))
    if not seconds:
        raise ValueError(f"Файл меток времени пуст: {path}")
    stamps = np.asarray(seconds, dtype=np.float64)
    return stamps - stamps[0]


def read_oxts_dir(oxts_dir):
  
    oxts_dir = Path(oxts_dir)
    # все файлы измерений заезда
    files = sorted((oxts_dir / "data").glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"Не найдены файлы OXTS в {oxts_dir / 'data'}")
    rows = []
    for file in files:
        # один файл — одно измерение из 30 чисел
        row = np.array(file.read_text().split(), dtype=np.float64)
        if row.size != len(OXTS_FIELDS):
            raise ValueError(f"{file}: ожидалось {len(OXTS_FIELDS)} значений, получено {row.size}")
        rows.append(row)
    # таблица измерений и время
    values = np.vstack(rows)
    timestamps = read_timestamps(oxts_dir / "timestamps.txt")
    n = min(len(values), len(timestamps))
    return OxtsData(values=values[:n], timestamps=timestamps[:n])


def mercator_scale(lat_deg):
    """масштаб проекции Меркатора на заданной широте"""
    return float(np.cos(np.deg2rad(lat_deg)))


def latlon_to_mercator(lat_deg, lon_deg, scale):
    """Широта/долгота (градусы) - координаты (восток, север) в метрах"""
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    # проекция Меркатора: долгота  - восток, широта - север
    x = scale * EARTH_RADIUS_M * np.deg2rad(lon)
    y = scale * EARTH_RADIUS_M * np.log(np.tan(np.pi / 4.0 + np.deg2rad(lat) / 2.0))
    return x, y


def mercator_to_latlon(x, y, scale):
    """обратное преобразование: метры -широта/долгота (градусы)"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lon = np.rad2deg(x / (scale * EARTH_RADIUS_M))
    lat = np.rad2deg(2.0 * np.arctan(np.exp(y / (scale * EARTH_RADIUS_M))) - np.pi / 2.0)
    return lat, lon


def rotation_from_rpy(roll, pitch, yaw):
    """матрица поворота, углы в радианах"""
    # три поворота вокруг осей x, y, z
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def oxts_to_poses(oxts):
    # координаты в метрах
    scale = mercator_scale(oxts["lat"][0])
    x, y = latlon_to_mercator(oxts["lat"], oxts["lon"], scale)
    z = oxts["alt"]
    # начало координат - положение в первом кадре
    origin = np.array([x[0], y[0], z[0]])

    # для каждого кадра - матрица 4x4: поворот и положение
    poses = np.tile(np.eye(4), (len(oxts), 1, 1))
    for i in range(len(oxts)):
        poses[i, :3, :3] = rotation_from_rpy(oxts["roll"][i], oxts["pitch"][i], oxts["yaw"][i])
        poses[i, :3, 3] = np.array([x[i], y[i], z[i]]) - origin
    return poses


class Calibration:
    """калибровка выбранной камеры"""

    def __init__(self, K, P, T_cam_imu, image_size, baseline):
        self.K = K        # матрица внутренних параметров (3x3)
        self.P = P            # проекционная матрица (3x4)
        self.T_cam_imu = T_cam_imu           # переход из системы IMU в систему камеры (4x4)
        self.image_size = image_size        # пиксели
        self.baseline = baseline                # расстояние до второй камеры, м


def read_calib_file(path):
    """читает калибровочный файл KITTI формата ``ключ: числа`` """
    data = {}
    for line in Path(path).read_text().splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        try:
            data[key.strip()] = np.array(value.split(), dtype=np.float64)
        except ValueError:
            continue
    return data


def _rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = translation.reshape(3)
    return transform


def load_calibration(calib_dir, camera=2):
    """собирает калибровку камеры из трёх файлов KITTI"""
    calib_dir = Path(calib_dir)
    cam = read_calib_file(calib_dir / "calib_cam_to_cam.txt")
    velo = read_calib_file(calib_dir / "calib_velo_to_cam.txt")
    imu = read_calib_file(calib_dir / "calib_imu_to_velo.txt")

    name = f"{camera:02d}"
    # проекционная матрица камеры и матрица внутренних параметров
    P = cam[f"P_rect_{name}"].reshape(3, 4)
    K = P[:3, :3].copy()

    # цепочка переходов: IMU -лидар - камера 0 - выбранная камера
    R_rect = np.eye(4)
    R_rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)
    T_shift = np.eye(4)
    T_shift[0, 3] = P[0, 3] / P[0, 0]

    T_velo_imu = _rigid(imu["R"], imu["T"])
    T_cam0_velo = _rigid(velo["R"], velo["T"])
    T_cam_imu = T_shift @ R_rect @ T_cam0_velo @ T_velo_imu

    # расстояние до второй камеры стереопары
    pair = {0: 1, 1: 0, 2: 3, 3: 2}[camera]
    P_pair = cam[f"P_rect_{pair:02d}"].reshape(3, 4)
    baseline = abs(P[0, 3] - P_pair[0, 3]) / P[0, 0]

    size = cam[f"S_rect_{name}"]
    return Calibration(
        K=K, P=P, T_cam_imu=T_cam_imu, image_size=(int(size[0]), int(size[1])), baseline=float(baseline)
    )


class KittiRawDrive:
    """один заезд KITTI raw: кадры камеры, калибровка, OXTS и эталонные позы"""

    def __init__(self, data_root, date, drive, camera=2):
        self.date = date
        self.drive = drive
        self.camera = camera
        self.name = f"{date}_drive_{drive}_sync"

        date_dir = Path(data_root) / date
        self.drive_dir = date_dir / self.name
        if not self.drive_dir.is_dir():
            raise FileNotFoundError(
                f"Заезд не найден: {self.drive_dir}. Сначала скачайте его "
                f"(navcore.kitti.ensure_drive)."
            )

        image_dir = self.drive_dir / f"image_{camera:02d}"
        # пути к кадрам
        self.image_paths = sorted((image_dir / "data").glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"Нет кадров в {image_dir / 'data'}")

        # калибровка, GPS/IMU и время кадров
        self.calib = load_calibration(date_dir, camera)
        self.oxts = read_oxts_dir(self.drive_dir / "oxts")
        self.timestamps = read_timestamps(image_dir / "timestamps.txt")

        # на случай расхождения длин всё обрезается до общей длины
        n = min(len(self.image_paths), len(self.oxts), len(self.timestamps))
        self.image_paths = self.image_paths[:n]
        self.timestamps = self.timestamps[:n]
        self.oxts = OxtsData(self.oxts.values[:n], self.oxts.timestamps[:n])

        # эталонные позы автомобиля и камеры
        self.poses_imu = oxts_to_poses(self.oxts)
        self.poses_cam = self.poses_imu @ np.linalg.inv(self.calib.T_cam_imu)

    def __len__(self):
        return len(self.image_paths)

    def load_image(self, index):
        """цветной кадр в формате BGR (H, W, 3), uint8."""
        image = cv2.imread(str(self.image_paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Не удалось прочитать кадр {self.image_paths[index]}")
        return image

    def load_gray(self, index):
        """кадр в оттенках серого (H, W), uint8."""
        return cv2.cvtColor(self.load_image(index), cv2.COLOR_BGR2GRAY)

    @property
    def positions(self):
        """эталонные положения автомобиля (N, 3): восток, север, верх, м."""
        return self.poses_imu[:, :3, 3]

    @property
    def speeds(self):
        """эталонная скорость вперёд по данным OXTS (GPS/IMU) м/с. В навигации напрямую не используется: по ней имитируется колёсный датчик"""
        return self.oxts["vf"]

    @property
    def yaws(self):
        """курс автомобиля (N,), рад; 0 — на восток, плюс — против часовой."""
        return self.oxts["yaw"]

    def summary(self):
        """краткая сводка по заезду для отчётов и проверки загрузки."""
        from navcore.metrics import path_length

        duration = float(self.timestamps[-1] - self.timestamps[0])
        height, width = self.load_gray(0).shape
        return {
            "drive": self.name,
            "camera": self.camera,
            "frames": len(self),
            "image_size": [width, height],
            "duration_s": round(duration, 2),
            "fps": round((len(self) - 1) / duration, 2) if duration > 0 else None,
            "path_length_m": round(path_length(self.positions[:, :2]), 2),
            "mean_speed_mps": round(float(np.mean(self.speeds)), 2),
            "max_speed_mps": round(float(np.max(self.speeds)), 2),
            "focal_px": round(float(self.calib.K[0, 0]), 2),
            "baseline_m": round(self.calib.baseline, 4),
        }


# файл датасета проекта: сборка одного архива и восстановление из него

README_NAME = "DATASET_README.txt"

README_TEMPLATE = """Датасет проекта: заезды {drives} из KITTI Raw Data ({date}), камера image_{camera:02d}, GPS/IMU, калибровка.
Источник: KITTI Vision Benchmark Suite, https://www.cvlibs.net/datasets/kitti/raw_data.php
Авторы: Geiger A., Lenz P., Stiller C., Urtasun R.
Лицензия: CC BY-NC-SA 3.0 (только некоммерческое использование, с указанием авторов).
Число кадров:
{frame_counts}
"""

def build_dataset_archive(data_root, date, drives, camera, out_path):
    """сбор архива датасета из уже скачанных заездов"""
    data_root, out_path = Path(data_root), Path(out_path)
    # папка даты съёмки и нужные части заезда
    date_dir = data_root / date
    parts = (f"image_{camera:02d}", "oxts")

    # список файлов: сначала калибровка
    files = [date_dir / name for name in CALIB_FILES]
    frame_counts = {}
    # кадры и GPS каждого заезда
    for drive in drives:
        drive_dir = date_dir / f"{date}_drive_{drive}_sync"
        if not drive_dir.is_dir():
            raise FileNotFoundError(f"Заезд {drive} не скачан: {drive_dir}")
        for part in parts:
            files.extend(sorted(p for p in (drive_dir / part).rglob("*") if p.is_file()))
        frame_counts[drive] = len(list((drive_dir / parts[0] / "data").glob("*.png")))
    # проверка, что все файлы на месте
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Не найдены файлы: {missing[:3]}")

    # описание датасета: источник, авторы, лицензия, состав
    readme = README_TEMPLATE.format(
        date=date,
        drives=", ".join(drives),
        camera=camera,
        frame_counts="\n".join(f"  {d}: {n}" for d, n in frame_counts.items()),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # архив сначала пишется во временный файл
    temporary = out_path.with_name(out_path.name + ".part")
    # PNG уже сжаты, поэтому файлы складываются без повторного сжатия
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as zf:
        # описание и все файлы с путями относительно корня данных
        zf.writestr(README_NAME, readme)
        for file in files:
            zf.write(file, file.relative_to(data_root).as_posix())
    # архив готов, переименовываем
    temporary.replace(out_path)
    return {
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 1),
        "files": len(files) + 1,
        "frames": frame_counts,
    }


def restore_dataset_archive(archive_path, data_root):
    """распаковывает архив датасета в data_root и возвращает номера заездов"""
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    # распаковка
    with zipfile.ZipFile(archive_path) as zf:
        members = [m for m in zf.namelist() if m != README_NAME]
        zf.extractall(data_root, members)
        zf.extract(README_NAME, data_root)
    drives = []
    # отмечаем заезды как готовые к работе
    for drive_dir in sorted(data_root.glob("*/*_drive_*_sync")):
        (drive_dir / ".complete").write_text("ok")
        drives.append(drive_dir.name.split("_drive_")[1].split("_")[0])
    return drives
