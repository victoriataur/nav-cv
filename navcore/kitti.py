import urllib.request
import zipfile
from pathlib import Path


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
