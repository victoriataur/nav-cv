"""метрики: ошибки траектории (ATE, RPE) и качество детекции (IoU, AP, mAP)"""

import numpy as np


# метрики качества траекторий: длина пути, ATE, RPE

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


# собственный расчёт метрик детекции: IoU, Precision, Recall, AP, mAP

def box_area(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def intersection_matrix(a, b):
    """площади пересечения каждой рамки из a (N, 4) с каждой из b (M, 4)"""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    # левый верхний и правый нижний угол пересечения
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    size = np.clip(right_bottom - left_top, 0, None)
    return size[..., 0] * size[..., 1]


def iou_matrix(a, b):
    """матрица IoU (N, M)"""
    inter = intersection_matrix(a, b)
    # объединение = сумма площадей минус пересечение
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def average_precision(recall, precision):
    """площадь под кривой Precision(Recall) с невозрастающей огибающей"""
    # дополняем кривую крайними точками
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[0.0], precision, [0.0]])
    # делаем кривую невозрастающей
    p = np.maximum.accumulate(p[::-1])[::-1]
    # площадь под кривой - сумма прямоугольников
    changed = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[changed + 1] - r[changed]) * p[changed + 1]))


def match_frame(gt, pred, label, iou_threshold):
    """сопоставление рамок одного кадра"""
    # эталонные рамки нужного класса и области «не учитывать»
    gt_boxes = np.asarray([b for b, l in zip(gt["boxes"], gt["labels"]) if l == label],
                          dtype=np.float64).reshape(-1, 4)
    ignore = np.asarray(gt.get("ignore", []), dtype=np.float64).reshape(-1, 4)
    # найденные рамки нужного класса
    keep = [i for i, l in enumerate(pred["labels"]) if l == label]
    if not keep:
        return len(gt_boxes), []
    boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)[keep]
    scores = np.asarray(pred["scores"], dtype=np.float64)[keep]
    # сначала проверяются самые уверенные
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]

    # IoU каждой найденной рамки с каждой эталонной; доля рамки внутри области «не учитывать»
    ious = iou_matrix(boxes, gt_boxes) if len(gt_boxes) else np.zeros((len(boxes), 0))
    inside_ignore = np.zeros(len(boxes))
    if len(ignore):
        inside_ignore = intersection_matrix(boxes, ignore).max(axis=1) / np.maximum(box_area(boxes), 1e-12)

    records = []
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for i in range(len(boxes)):
        # ищем ещё не занятую эталонную рамку с наибольшим IoU
        candidates = np.where(~taken)[0]
        if len(candidates):
            best = candidates[np.argmax(ious[i, candidates])]
            if ious[i, best] >= iou_threshold:
                taken[best] = True
                records.append((scores[i], 1))                # верное срабатывание
                continue
        # рамка в области «не учитывать» не считается ошибкой
        if inside_ignore[i] > 0.5:
            continue
        records.append((scores[i], 0))                         # ложное срабатывание
    return len(gt_boxes), records


def empty_result(n_gt, n_pred, ap):
    """результат, когда посчитать кривую нельзя (нет объектов или нет детекций)"""
    return {"ap": ap, "precision": ap, "recall": ap, "f1": ap, "threshold": None, "n_gt": n_gt, "n_pred": n_pred}


def evaluate_class(ground_truth, predictions, label, iou_threshold=0.5):
    """метрики одного класса по всем кадрам"""
    # сопоставление рамок на каждом кадре
    n_gt, records = 0, []
    for gt, pred in zip(ground_truth, predictions):
        frame_gt, frame_records = match_frame(gt, pred, label, iou_threshold)
        n_gt += frame_gt
        records += frame_records
    if n_gt == 0:
        return empty_result(0, len(records), None)
    if not records:
        return empty_result(n_gt, 0, 0.0)

    # все рамки со всех кадров - по убыванию уверенности
    records.sort(key=lambda item: -item[0])
    scores = np.array([r[0] for r in records])
    hits = np.array([r[1] for r in records])
    # число верных и ложных срабатываний при каждом пороге
    tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
    recall = tp / n_gt
    precision = tp / (tp + fp)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # рабочая точка - порог с наибольшей F1
    best = int(np.argmax(f1))
    return {
        "ap": round(average_precision(recall, precision), 4),
        "precision": round(float(precision[best]), 4),
        "recall": round(float(recall[best]), 4),
        "f1": round(float(f1[best]), 4),
        "threshold": round(float(scores[best]), 3),
        "n_gt": int(n_gt),
        "n_pred": int(len(records)),
    }


def evaluate_detections(ground_truth, predictions, classes, iou_threshold=0.5):
    """метрики по всем классам и mAP (среднее AP по классам, у которых есть объекты)"""
    if len(ground_truth) != len(predictions):
        raise ValueError("Число кадров в эталоне и в результатах детектора должно совпадать")
    per_class = {name: evaluate_class(ground_truth, predictions, name, iou_threshold) for name in classes}
    aps = [m["ap"] for m in per_class.values() if m["ap"] is not None]
    return {
        "iou_threshold": iou_threshold,
        "mAP": round(float(np.mean(aps)), 4) if aps else None,
        "classes": per_class,
    }


def remap_labels(items, mapping, to_ignore=False):
    """переводит метки в другие названия. mapping: старая метка - новая или None. Метки с None и отсутствующие в mapping удаляются, при to_ignore=True их рамки добавляются в области «не учитывать» (для эталона)"""
    result = []
    for item in items:
        keep = [i for i, label in enumerate(item["labels"]) if mapping.get(label)]
        new = {
            "boxes": [item["boxes"][i] for i in keep],
            "labels": [mapping[item["labels"][i]] for i in keep],
        }
        if "scores" in item:
            new["scores"] = [item["scores"][i] for i in keep]
        if "ignore" in item or to_ignore:
            ignore = list(item.get("ignore", []))
            if to_ignore:
                ignore += [item["boxes"][i] for i in range(len(item["labels"])) if i not in keep]
            new["ignore"] = ignore
        result.append(new)
    return result
