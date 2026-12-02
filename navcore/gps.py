"""GPS: имитация измерений со сбоями и монитор качества сигнала"""

import numpy as np


# имитатор измерений GPS с управляемыми сбоями

class GpsFault:
    """один сбой GPS на интервале времени [start, end), секунды"""

    def __init__(self, kind, start, end, sigma=8.0, offset=(15.0, -10.0), on_s=2.0, off_s=5.0):
        self.kind = kind  # 'outage', 'noise', 'jump' или 'intermittent'
        self.start = start
        self.end = end
        self.sigma = sigma  # для 'noise': СКО шума на интервале, м
        self.offset = offset  # для 'jump': смещение (восток, север), м
        self.on_s = on_s  # для 'intermittent': сколько секунд сигнал есть
        self.off_s = off_s  # для 'intermittent': сколько секунд сигнала нет


class GpsScenario:
    """сценарий эксперимента: название и список сбоев"""

    def __init__(self, name, title, faults=None):
        self.name = name
        self.title = title
        self.faults = faults or []

    def intervals(self):
        return [(fault.start, fault.end) for fault in self.faults]


class GpsMeasurements:
    """измерения GPS по кадрам заезда"""

    def __init__(self, xy, valid, reported_sigma):
        self.xy = xy                # (N, 2), метры; NaN там, где измерения нет
        self.valid = valid          # (N,), True там, где измерение есть
        self.reported_sigma = reported_sigma       # (N,), точность по сообщению приёмника, м


def simulate_gps(reference_xy, timestamps, scenario=None, sigma=1.0, rate_hz=1.0, seed=0):
    """строит измерения GPS по эталонной траектории (N, 2) и сценарию сбоев"""
    reference_xy = np.asarray(reference_xy, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    n = len(timestamps)
    rng = np.random.default_rng(seed)

    # измерение приходит в первом кадре каждого периода
    period = 1.0 / rate_hz
    slot = np.floor((timestamps - timestamps[0]) / period + 1e-9).astype(int)
    valid = np.concatenate([[True], slot[1:] != slot[:-1]])

    # шум и заявленная точность для каждого кадра (сначала - без сбоев)
    noise_sigma = np.full(n, sigma)
    reported = np.full(n, sigma)
    offset = np.zeros((n, 2))

    for fault in (scenario.faults if scenario else []):
        # кадры, попадающие в интервал сбоя
        inside = (timestamps >= fault.start) & (timestamps < fault.end)
        # сигнала нет
        if fault.kind == "outage":
            valid &= ~inside
        # шум вырос, приёмник об этом сообщает
        elif fault.kind == "noise":
            noise_sigma[inside] = fault.sigma
            reported[inside] = fault.sigma
        # координаты смещены, приёмник этого не замечает
        elif fault.kind == "jump":
            offset[inside] = fault.offset
        # сигнал то есть, то нет
        elif fault.kind == "intermittent":
            phase = (timestamps - fault.start) % (fault.on_s + fault.off_s)
            valid &= ~(inside & (phase >= fault.on_s))
        else:
            raise ValueError(f"Неизвестный вид сбоя: {fault.kind!r}")

    # измерение = эталон + шум + смещение
    xy = reference_xy + rng.normal(size=(n, 2)) * noise_sigma[:, None] + offset
    # там, где измерения нет, координаты не определены
    xy[~valid] = np.nan
    return GpsMeasurements(xy=xy, valid=valid, reported_sigma=reported)


def standard_scenarios(duration, start=None):
    """набор сценариев сбоев для заезда длительностью duration секунд. Сбой начинается через четверть заезда, но не раньше 10 с, сценарии, которые не помещаются в заезд, пропускаются"""
    if start is None:
        start = max(10.0, round(0.25 * duration))
    margin = 3.0                   # после сбоя должно остаться время на восстановление
    scenarios = [GpsScenario("nominal", "GPS исправен")]

    def fits(length):
        return start + length + margin <= duration

    for length in (10, 30, 60):
        if fits(length):
            scenarios.append(
                GpsScenario(
                    f"outage_{length}",
                    f"Отключение на {length} с",
                    [GpsFault("outage", start, start + length)],
                )
            )
    if fits(20):
        scenarios.append(
            GpsScenario("noise", "Шум 8 м в течение 20 с", [GpsFault("noise", start, start + 20, sigma=8.0)])
        )
        scenarios.append(
            GpsScenario(
                "jumps",
                "Скачки координат",
                [
                    GpsFault("jump", start, start + 4, offset=(15.0, -10.0)),
                    GpsFault("jump", start + 12, start + 16, offset=(-20.0, 12.0)),
                ],
            )
        )
    if fits(35):
        scenarios.append(
            GpsScenario(
                "intermittent",
                "Прерывистый сигнал (2 с есть, 5 с нет)",
                [GpsFault("intermittent", start, start + 35)],
            )
        )
    return scenarios


# монитор качества GPS: решает, можно ли доверять очередному измерению

CHI2_2DOF_999 = 13.8


class MonitorConfig:
    """настройки монитора качества GPS"""

    def __init__(
        self, max_reported_sigma_m=15.0, gate_chi2=CHI2_2DOF_999, max_rejections=6, lost_after_s=2.5
    ):
        self.max_reported_sigma_m = max_reported_sigma_m                  # измерение хуже этой точности не используется
        self.gate_chi2 = gate_chi2                                        # порог согласованности с прогнозом
        self.max_rejections = max_rejections                              # после стольких отказов подряд GPS принимается
        self.lost_after_s = lost_after_s                                  # без измерений дольше - сигнал потерян

    @staticmethod
    def from_dict(values):
        return MonitorConfig(**(values or {}))


class GpsMonitor:
    def __init__(self, config=None):
        self.config = config or MonitorConfig()
        self.consecutive_rejections = 0
        self.last_accept_time = None
        self.last_measurement_time = None
        self.counts = {"missing": 0, "low_accuracy": 0, "outlier": 0, "accepted": 0, "forced": 0}

    def decide(self, time, available, reported_sigma=0.0, mahalanobis2=0.0):
        """решение по измерению в момент time"""
        # измерения нет
        if not available:
            decision = "missing"
        else:
            # измерение пришло - запоминаем время
            self.last_measurement_time = time
            # приёмник сам сообщает о плохой точности
            if reported_sigma > self.config.max_reported_sigma_m:
                decision = "low_accuracy"
            # измерение не согласуется с прогнозом фильтра (скачок)
            elif mahalanobis2 > self.config.gate_chi2:
                self.consecutive_rejections += 1
                # слишком много отказов подряд, ошибается сам фильтр
                if self.consecutive_rejections >= self.config.max_rejections:
                    decision = "forced"
                else:
                    decision = "outlier"
            else:
                # измерение принимается
                decision = "accepted"
        # принятое измерение сбрасывает счётчик отказов
        if decision in ("accepted", "forced"):
            self.consecutive_rejections = 0
            self.last_accept_time = time
        self.counts[decision] += 1
        return decision

    def status(self, time):
        """состояние сигнала в момент time: GOOD, DEGRADED или LOST"""
        limit = self.config.lost_after_s
        # измерение недавно принято - сигнал в порядке
        if self.last_accept_time is not None and time - self.last_accept_time <= limit:
            return "GOOD"
        # измерения приходят, но отбрасываются
        if self.last_measurement_time is not None and time - self.last_measurement_time <= limit:
            return "DEGRADED"
        return "LOST"
