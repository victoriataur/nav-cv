"""графики и картинки: траектории, рамки объектов, кадры итогового видео"""

from pathlib import Path
import matplotlib


# графики только сохраняются в файлы
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectories(trajectories, title="", save_path=None):
    """рисует одну или несколько траекторий на плоскости «восток-север». Возвращает объект Figure при save_path сохраняет png"""
    # новый рисунок
    fig, ax = plt.subplots(figsize=(7, 7))
    # каждая траектория - это отдельная линия
    for label, points in trajectories.items():
        points = np.asarray(points)
        ax.plot(points[:, 0], points[:, 1], label=label, linewidth=1.8)
    # старт и финиш отмечаются по первой траектории
    first = np.asarray(next(iter(trajectories.values())))
    ax.scatter(first[0, 0], first[0, 1], color="green", zorder=3, label="старт")
    ax.scatter(first[-1, 0], first[-1, 1], color="red", zorder=3, label="финиш")
    # подписи осей и сетка
    ax.set_xlabel("Восток, м")
    ax.set_ylabel("Север, м")
    ax.set_title(title)
    # одинаковый масштаб по осям, чтобы форма пути не искажалась
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend()
    # сохранение в файл
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_speed(timestamps, speeds, title="", save_path=None):
    """график скорости автомобиля по времени (м/с и км/ч)"""
    # график скорости по времени
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(timestamps, speeds, linewidth=1.5)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Скорость, м/с")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    # вторая ось справа с той же скоростью
    kmh = ax.secondary_yaxis("right", functions=(lambda v: v * 3.6, lambda v: v / 3.6))
    kmh.set_ylabel("км/ч")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_position_errors(timestamps, errors, title="", save_path=None):
    """график ошибки положения по времени для одного или нескольких вариантов"""
    # по линии ошибки на каждый вариант
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for label, values in errors.items():
        ax.plot(timestamps[: len(values)], values, label=label, linewidth=1.6)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Ошибка положения, м")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_gps_scenario(
    reference_xy, timestamps, tracks, errors, gps_xy, fault_intervals, title="", save_path=None
):
    """сценарий сбоя GPS: траектории на карте и ошибка положения по времени"""
    # два графика рядом: слева карта, справа ошибка по времени
    fig, (ax_map, ax_err) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    # интервалы сбоя закрашиваются красным
    in_fault = np.zeros(len(timestamps), dtype=bool)
    for start, end in fault_intervals:
        in_fault |= (timestamps >= start) & (timestamps < end)
        ax_err.axvspan(start, end, color="red", alpha=0.10)

    # эталонная траектория
    ax_map.plot(reference_xy[:, 0], reference_xy[:, 1], color="black", linewidth=2.2, label="эталон")
    # участок маршрута, где был сбой GPS
    if in_fault.any():
        segment = np.where(in_fault[:, None], reference_xy, np.nan)
        ax_map.plot(segment[:, 0], segment[:, 1], color="red", linewidth=6, alpha=0.25, label="участок сбоя")
    # точки измерений GPS
    ax_map.scatter(gps_xy[:, 0], gps_xy[:, 1], s=9, color="gray", alpha=0.7, label="измерения GPS", zorder=2)
    for label, track in tracks.items():
        # траектории трёх способов оценки положения
        ax_map.plot(track[:, 0], track[:, 1], linewidth=1.5, label=label)
    # границы карты с небольшим запасом
    span = np.ptp(reference_xy, axis=0).max() * 0.15 + 10
    ax_map.set_xlim(reference_xy[:, 0].min() - span, reference_xy[:, 0].max() + span)
    ax_map.set_ylim(reference_xy[:, 1].min() - span, reference_xy[:, 1].max() + span)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("Восток, м")
    ax_map.set_ylabel("Север, м")
    ax_map.grid(True, alpha=0.3)
    ax_map.legend(fontsize=8)

    for label, values in errors.items():
        # ошибки могут отличаться в сотни раз, поэтому шкала логарифмическая
        ax_err.plot(timestamps, np.maximum(values, 1e-2), linewidth=1.5, label=label)
    ax_err.set_yscale("log")
    ax_err.set_xlabel("Время, с")
    ax_err.set_ylabel("Ошибка положения, м (логарифмическая шкала)")
    ax_err.grid(True, which="both", alpha=0.3)
    ax_err.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def _save(fig, save_path):
    # папка создаётся, если её нет
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150) 
