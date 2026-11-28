"""визуальная одометрия: сопоставление точек, геометрия двух кадров, накопление траектории"""

import numpy as np


def hamming_distance_matrix(desc1, desc2):
    """матрица расстояний Хэмминга между двумя наборами дескрипторов"""
    desc1 = np.ascontiguousarray(desc1, dtype=np.uint8)
    desc2 = np.ascontiguousarray(desc2, dtype=np.uint8)
    if desc1.shape[1] % 8 != 0 or desc1.shape[1] != desc2.shape[1]:
        raise ValueError("Длина дескрипторов должна совпадать и быть кратна 8 байтам")
    # дескриптор (32 байта) рассматривается как 4 числа по 64 бита
    words1 = desc1.view(np.uint64)
    words2 = desc2.view(np.uint64)
    distances = np.zeros((len(desc1), len(desc2)), dtype=np.uint16)
    # XOR оставляет единицы там, где биты различаются, bitwise_count считает их число
    for k in range(words1.shape[1]):
        distances += np.bitwise_count(words1[:, k, None] ^ words2[None, :, k]).astype(np.uint16)
    return distances


def match_descriptors(desc1, desc2, ratio=0.8, cross_check=True):
    """сопоставляет дескрипторы: тест отношения и взаимная проверка"""
    empty = np.zeros(0, dtype=np.int64)
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) < 2:
        return empty, empty

    # расстояния между всеми парами дескрипторов
    distances = hamming_distance_matrix(desc1, desc2)
    rows = np.arange(len(desc1))
    # для каждой точки первого кадра - ближайшая точка второго
    best = np.argmin(distances, axis=1)
    # тест отношения: лучший кандидат должен быть заметно ближе второго
    two_smallest = np.partition(distances, 1, axis=1)[:, :2].astype(np.float64)
    keep = two_smallest[:, 0] < ratio * two_smallest[:, 1]
    if cross_check:
        # взаимная проверка: пара должна быть лучшей и в обратную сторону
        reverse_best = np.argmin(distances, axis=0)
        keep &= reverse_best[best] == rows
    return rows[keep], best[keep]
