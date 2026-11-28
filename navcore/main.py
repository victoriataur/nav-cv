import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from navcore.config import load_config
from navcore.kitti import build_dataset_archive, ensure_drive, KittiRawDrive
from navcore.plots import plot_speed, plot_trajectories


# вспомогательные функции 

def load_drive(config, drive_id, download=True):
    """загружает заезд KITTI """ 
    data = config["data"]
    if download:
        ensure_drive(data["root"], data["date"], drive_id)
    return KittiRawDrive(data["root"], data["date"], drive_id, data["camera"])


def save_json(path, payload):
    """сохранение словаря в файл JSON"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# данные 

def run_reference(config, drive_id, download=True):
    """эталонная траектория заезда: график пути, график скорости"""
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

    # число кадров, длина пути, скорость
    summary = drive.summary()
    save_json(out_dir / "summary.json", summary)
    return summary



def make_parser():
    """описание команд и их параметров"""
    parser = argparse.ArgumentParser(description="Навигация ТС при неустойчивом GPS на основе компьютерного зрения")
    parser.add_argument("--config", default=None, help="путь к файлу настроек")
    commands = parser.add_subparsers(dest="command", required=True)

    # у всех команд, кроме dataset, есть номер заезда
    for name in ("reference",):
        command = commands.add_parser(name)
        command.add_argument("--drive", default="0016", help="номер заезда, например 0016")
        command.add_argument("--no-download", action="store_true", help="не скачивать данные")

    dataset = commands.add_parser("dataset")
    dataset.add_argument("--out", default="dataset_kitti_nav.zip", help="куда сохранить архив")
    return parser


def main():
    args = make_parser().parse_args()
    config = load_config(args.config)
    download = not getattr(args, "no_download", False)

    # выбор этапа по названию команды
    if args.command == "reference":
        result = run_reference(config, args.drive, download)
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
