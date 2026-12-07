"""загрузка конфигурации проекта из YAML"""

import os
from pathlib import Path

import yaml

# корень проекта и файл настроек по умолчанию
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


# значения по умолчанию на случай, если чего-то нет в файле настроек
DEFAULTS = {
    "data": {"root": "data", "date": "2011_09_30", "camera": 2, "drives": ["0016", "0027", "0034"]},
    "vo": {
        "frontend": "klt",
        "estimator": "opencv",
        "matcher": "own",
        "n_features": 2000,
        "ransac_iterations": 500,
        "threshold_px": 1.0,
        "min_step_m": 0.01,
        "rotation_only_below_m": 0.1,
        "use_rotation_only": True,
        "min_inliers": 30,
        "seed": 0,
        "speed_scale_error": 0.0,
        "speed_noise_mps": 0.0,
    },
    "gps": {"sigma_m": 1.0, "rate_hz": 1.0, "seeds": 5},
    "ekf": {
        "k_forward": 0.03,
        "k_lateral": 0.02,
        "sigma_step_m": 0.005,
        "sigma_theta_deg": 0.12,
        "init_sigma_xy_m": 1.0,
        "init_sigma_theta_deg": 3.0,
    },
    "monitor": {"max_reported_sigma_m": 15.0, "gate_chi2": 13.8, "max_rejections": 15, "lost_after_s": 2.5},
    "detection": {
        "weights": "weights/model1.pt",
        "base_weights": "yolo11s.pt",
        "imgsz": 960,
        "conf": 0.25,
        "mask_margin_px": 8,
    },
    "results_dir": "results",
}


def load_config(path=None):
    """читает конфигурацию и приводит пути к абсолютным"""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as file:
        # настройки из файла
        loaded = yaml.safe_load(file) or {}

    # если чего-то нет в файле, то берутся значения по умолчанию
    config = {**DEFAULTS, **loaded}
    for section in ("data", "vo", "gps", "ekf", "monitor", "detection"):
        config[section] = {**DEFAULTS[section], **(loaded.get(section) or {})}

    # путь к данным можно задать переменной окружения NAV_DATA_ROOT (в Colab)
    data_root = os.environ.get("NAV_DATA_ROOT", config["data"]["root"])
    config["data"]["root"] = str(_absolute(data_root))
    # относительные пути - абсолютные
    config["results_dir"] = str(_absolute(config["results_dir"]))
    config["detection"]["weights"] = str(_absolute(config["detection"]["weights"]))
    return config


def _absolute(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path
