"""модульные тесты: отдельные алгоритмы на примерах с известным ответом"""

import numpy as np
import pytest

from navcore.kitti import latlon_to_mercator, mercator_scale, mercator_to_latlon

# данные и настройки 

def test_mercator_roundtrip():
    scale = mercator_scale(49.0)
    x, y = latlon_to_mercator([49.0, 49.01], [8.4, 8.42], scale)
    lat, lon = mercator_to_latlon(x, y, scale)
    assert np.allclose(lat, [49.0, 49.01], atol=1e-10)
    assert np.allclose(lon, [8.4, 8.42], atol=1e-10)
