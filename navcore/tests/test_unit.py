"""модульные тесты: отдельные алгоритмы на примерах с известным ответом"""

import numpy as np
import pytest

from navcore.config import load_config
from navcore.kitti import latlon_to_mercator, mercator_scale, mercator_to_latlon

# данные и настройки 

def test_mercator_roundtrip():
    scale = mercator_scale(49.0)
    x, y = latlon_to_mercator([49.0, 49.01], [8.4, 8.42], scale)
    lat, lon = mercator_to_latlon(x, y, scale)
    assert np.allclose(lat, [49.0, 49.01], atol=1e-10)
    assert np.allclose(lon, [8.4, 8.42], atol=1e-10)


def test_config_missing_keys_use_defaults(tmp_path):
    """неполный файл настроек не должен ломать загрузку"""
    partial = tmp_path / "partial.yaml"
    partial.write_text("data:\n  camera: 3\n", encoding="utf-8")
    config = load_config(partial)
    assert config["data"]["camera"] == 3
    assert config["data"]["date"] == "2011_09_30"
    assert config["results_dir"].endswith("results")
