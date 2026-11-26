import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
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
