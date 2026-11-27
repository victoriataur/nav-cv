"""метрики: ошибки траектории (ATE, RPE) и качество детекции (IoU, AP, mAP)"""

import numpy as np


def path_length(points):
    """длина ломаной, заданной точками (N, D), в тех же единицах, что и точки"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def umeyama_alignment(source, target):
    """поворот и сдвиг, совмещающие source с target (метод Умеямы)"""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or len(source) < 3:
        raise ValueError("Нужны два набора одинаковой формы, не менее 3 точек")
    # центры двух наборов точек
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    src, tgt = source - mu_s, target - mu_t
    # матрица связи между наборами
    covariance = tgt.T @ src / len(source)
    # поворот находится через сингулярное разложение
    u, _, vt = np.linalg.svd(covariance)
    sign = np.eye(source.shape[1])
    # поправка, чтобы получился поворот, а не зеркальное отражение
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1, -1] = -1.0
    R = u @ sign @ vt
    # сдвиг совмещает центры
    t = mu_t - R @ mu_s
    return R, t


def ate_rmse(estimated, reference, align=True):
    """ATE: среднеквадратичная ошибка положения"""
    estimated = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if align:
        # совмещаем оценку с эталоном поворотом и сдвигом
        R, t = umeyama_alignment(estimated, reference)
        estimated = estimated @ R.T + t
    # среднеквадратичное расстояние между соответствующими точками
    return float(np.sqrt(np.mean(np.sum((estimated - reference) ** 2, axis=1))))


def position_errors(estimated, reference):
    """ошибка положения в каждом кадре без выравнивания"""
    return np.linalg.norm(np.asarray(estimated) - np.asarray(reference), axis=1)


def rotation_angle_deg(R):
    """угол поворота матрицы в градусах"""
    trace = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def rpe(estimated_poses, reference_poses, delta=10):
    """RPE на интервале delta кадров. Возвращает среднеквадратичные ошибки перемещения (м) и поворота (градусы)"""
    n = len(reference_poses)
    if len(estimated_poses) != n:
        raise ValueError("Число оценённых и эталонных поз должно совпадать")
    if n <= delta:
        raise ValueError("Траектория короче интервала delta")
    # перемещение за delta кадров по эталону и по оценке
    ref_rel = np.linalg.inv(reference_poses[:-delta]) @ reference_poses[delta:]
    est_rel = np.linalg.inv(estimated_poses[:-delta]) @ estimated_poses[delta:]
    # их расхождение
    error = np.linalg.inv(ref_rel) @ est_rel
    translation = np.linalg.norm(error[:, :3, 3], axis=1)
    rotation = rotation_angle_deg(error[:, :3, :3])
    return {
        "delta_frames": delta,
        "trans_rmse_m": float(np.sqrt(np.mean(translation**2))),
        "rot_rmse_deg": float(np.sqrt(np.mean(rotation**2))),
    }


def trajectory_report(estimated_poses, reference_poses, delta=10):
    """сводка метрик траектории по позам T_world_body (N, 4, 4)"""
    est = estimated_poses[:, :3, 3]
    ref = reference_poses[:, :3, 3]
    # ошибка положения на плоскости без выравнивания
    errors_2d = position_errors(est[:, :2], ref[:, :2])
    length = path_length(ref[:, :2])
    relative = rpe(estimated_poses, reference_poses, delta)
    return {
        "frames": int(len(ref)),
        "path_length_m": round(length, 2),
        "ate_rmse_m": round(ate_rmse(est, ref, align=True), 3),
        "rpe_trans_rmse_m": round(relative["trans_rmse_m"], 4),
        "rpe_rot_rmse_deg": round(relative["rot_rmse_deg"], 4),
        "rpe_delta_frames": delta,
        "mean_error_m": round(float(errors_2d.mean()), 3),
        "max_error_m": round(float(errors_2d.max()), 3),
        "final_error_m": round(float(errors_2d[-1]), 3),
        "final_error_percent": round(float(errors_2d[-1] / length * 100), 3) if length > 0 else None,
    }
