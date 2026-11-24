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
