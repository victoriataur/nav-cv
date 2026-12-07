"""объединение одометрии и GPS: фильтр Калмана, три способа оценки положения, эксперимент"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from navcore.gps import GpsMonitor, MonitorConfig, simulate_gps, standard_scenarios
from navcore.plots import plot_gps_scenario


# расширенный фильтр Калмана (EKF): объединение визуальной одометрии и GPS

H_POSITION = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def wrap_angle(angle):
    """приводит угол к интервалу (-pi, pi]"""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


class EkfConfig:
    """настройки фильтра Калмана"""

    def __init__(
        self,
        k_forward=0.03,
        k_lateral=0.02,
        sigma_step_m=0.005,
        sigma_theta_deg=0.12,
        init_sigma_xy_m=1.0,
        init_sigma_theta_deg=3.0,
    ):
        self.k_forward = k_forward  # ошибка шага вдоль движения, доля от шага
        self.k_lateral = k_lateral  # ошибка шага поперёк движения, доля от шага
        self.sigma_step_m = sigma_step_m  # постоянная составляющая ошибки шага, м
        self.sigma_theta_deg = sigma_theta_deg  # ошибка поворота за шаг, градусы
        self.init_sigma_xy_m = init_sigma_xy_m  # начальная неопределённость положения, м
        self.init_sigma_theta_deg = init_sigma_theta_deg  # начальная неопределённость курса, градусы

    @staticmethod
    def from_dict(values):
        return EkfConfig(**(values or {}))


class PoseEKF:
    def __init__(self, x, y, theta, config=None):
        self.config = config or EkfConfig()
        # состояние: положение (x, y) и курс
        self.state = np.array([x, y, theta], dtype=np.float64)
        # ковариация: насколько мы не уверены в каждом элементе состояния
        self.P = np.diag(
            [
                self.config.init_sigma_xy_m**2,
                self.config.init_sigma_xy_m**2,
                np.radians(self.config.init_sigma_theta_deg) ** 2,
            ]
        )

    @property
    def position(self):
        return self.state[:2].copy()

    @property
    def position_sigma(self):
        """радиус неопределённости положения (корень из следа ковариации), м"""
        return float(np.sqrt(self.P[0, 0] + self.P[1, 1]))

    def predict(self, dx, dy, dtheta):
        """шаг прогноза по перемещению из одометрии (в системе автомобиля)"""
        x, y, theta = self.state
        # синус и косинус курса: перевод шага из системы автомобиля в мир
        c, s = np.cos(theta), np.sin(theta)
        # шаг вперёд и влево переводится в сдвиг на восток и на север
        self.state = np.array([x + c * dx - s * dy, y + s * dx + c * dy, wrap_angle(theta + dtheta)])
        # F — как ошибка состояния переходит на следующий шаг (производные модели)
        F = np.array([[1.0, 0.0, -s * dx - c * dy], [0.0, 1.0, c * dx - s * dy], [0.0, 0.0, 1.0]])
        # G — поворот ошибки одометрии из системы автомобиля в мир
        G = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # ошибка одометрии растёт с длиной шага
        step = float(np.hypot(dx, dy))
        cfg = self.config
        Q = np.diag(
            [
                (cfg.k_forward * step + cfg.sigma_step_m) ** 2,
                (cfg.k_lateral * step + cfg.sigma_step_m) ** 2,
                np.radians(cfg.sigma_theta_deg) ** 2,
            ]
        )
        # неопределённость после шага увеличивается
        self.P = F @ self.P @ F.T + G @ Q @ G.T

    def innovation(self, z, sigma):
        """невязка v, её ковариация S и квадрат расстояния Махаланобиса d2"""
        # невязка: разница между измерением GPS и прогнозом
        v = np.asarray(z, dtype=np.float64) - self.state[:2]
        # ковариация невязки: неопределённость прогноза плюс шум GPS
        S = H_POSITION @ self.P @ H_POSITION.T + np.eye(2) * sigma**2
        # расстояние Махаланобиса: насколько измерение «неожиданное»
        d2 = float(v @ np.linalg.solve(S, v))
        return v, S, d2

    def update(self, z, sigma):
        """коррекция по измерению положения. Возвращает d2 до коррекции"""
        v, S, d2 = self.innovation(z, sigma)
        # коэффициент усиления: насколько доверять измерению
        K = self.P @ H_POSITION.T @ np.linalg.inv(S)
        # исправление состояния
        self.state = self.state + K @ v
        self.state[2] = wrap_angle(self.state[2])
        # неопределённость после измерения уменьшается (форма Джозефа — устойчивая к ошибкам округления)
        I_KH = np.eye(3) - K @ H_POSITION
        R = np.eye(2) * sigma**2
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return d2

    def inflate_position(self, sigma):
        """увеличивает неопределённость положения (перед принудительным захватом GPS)"""
        self.P[0, 0] += sigma**2
        self.P[1, 1] += sigma**2


# оценка положения автомобиля тремя способами и их сравнение

METHODS = {"gps_only": "только GPS", "vo_only": "только одометрия", "fusion": "фьюжн (EKF)"}
# начальная выставка: курс определяется по GPS и одометрии, пока GPS исправен
ALIGN_S = 10.0  # не меньше 10 с (сбои в экспериментах начинаются не раньше)
ALIGN_PATH_M = 5.0  # автомобиль должен проехать не меньше 5 м — иначе курс не определить
ALIGN_FIXES = 3  # и получить не меньше трёх измерений GPS


def relative_motion_2d(poses):
    """перемещения между соседними позами в системе автомобиля. poses — (N, 4, 4) T_world_imu. Возвращает (N-1, 3): dx (вперёд), dy (влево), dtheta (поворот вокруг вертикали), то есть вход шага прогноза EKF"""
    # перемещение между соседними позами: обратная прошлая поза, умноженная на текущую
    relative = np.linalg.inv(poses[:-1]) @ poses[1:]
    # поворот вокруг вертикали из матрицы поворота
    dtheta = np.arctan2(relative[:, 1, 0], relative[:, 0, 0])
    return np.stack([relative[:, 0, 3], relative[:, 1, 3], dtheta], axis=1)


def integrate_motion(start_xy, start_theta, motion):
    """счисление пути: накопление перемещений от начальной точки. Возвращает (N, 3)"""
    states = np.zeros((len(motion) + 1, 3))
    states[0] = [start_xy[0], start_xy[1], start_theta]
    for k, (dx, dy, dtheta) in enumerate(motion):
        x, y, theta = states[k]
        c, s = np.cos(theta), np.sin(theta)
        states[k + 1] = [x + c * dx - s * dy, y + s * dx + c * dy, wrap_angle(theta + dtheta)]
    return states


def gps_only_track(gps, timestamps, window_s=3.0, max_extrapolation_s=2.0):
    """положение только по GPS. Возвращает (N, 2). Между измерениями положение экстраполируется по скорости, найденной из самих измерений (прямая по методу наименьших квадратов за последние window_s секунд). Экстраполяция длится не дольше max_extrapolation_s: после этого положение «замирает», как в навигаторе без других датчиков"""
    n = len(timestamps)
    track = np.zeros((n, 2))
    times = []
    points = []
    anchor = gps.xy[int(np.argmax(gps.valid))]
    anchor_time = timestamps[0]
    velocity = np.zeros(2)
    for k in range(n):
        now = timestamps[k]
        # пришло измерение — пересчитываем скорость по последним измерениям
        if gps.valid[k]:
            times.append(now)
            points.append(gps.xy[k])
            recent = [i for i, t in enumerate(times) if now - t <= window_s]
            if len(recent) >= 2:
                t = np.array([times[i] for i in recent]) - now
                # скорость — наклон прямой, проведённой через последние измерения
                velocity = np.polyfit(t, np.array([points[i] for i in recent]), 1)[0]
            else:
                velocity = np.zeros(2)
            anchor, anchor_time = gps.xy[k], now
        # между измерениями положение продлевается по скорости, но не дольше предела
        track[k] = anchor + velocity * min(now - anchor_time, max_extrapolation_s)
    return track


def alignment_done(k, timestamps, motion, gps):
    """можно ли закончить выставку на кадре k: прошло время, автомобиль проехал путь, есть измерения GPS"""
    if k == 0:
        return False
    # время с начала заезда
    elapsed = timestamps[k] - timestamps[0]
    # путь по одометрии
    path = np.sum(np.hypot(motion[:k, 0], motion[:k, 1]))
    # число измерений GPS
    fixes = np.count_nonzero(gps.valid[: k + 1])
    return elapsed >= ALIGN_S and path >= ALIGN_PATH_M and fixes >= ALIGN_FIXES


def alignment_frame(timestamps, motion, gps):
    """первый кадр, на котором выставка закончена (len(timestamps), если так и не закончилась)"""
    for k in range(len(timestamps)):
        if alignment_done(k, timestamps, motion, gps):
            return k
    return len(timestamps)


def initial_heading(motion, gps, end):
    """курс автомобиля на первом кадре по одометрии и GPS (без эталона и IMU). Путь по одометрии за время выставки строится с нулевым курсом. Затем ищется угол поворота, при котором этот путь лучше всего совпадает с точками GPS"""
    # путь по одометрии с нулевым начальным курсом
    track = integrate_motion((0.0, 0.0), 0.0, motion[:end])[:, :2]
    # точки GPS за время выставки
    valid = np.where(gps.valid[: end + 1])[0]
    # оба набора точек переносим в их центр
    a = track[valid] - track[valid].mean(axis=0)
    b = gps.xy[valid] - gps.xy[valid].mean(axis=0)
    # угол поворота по методу наименьших квадратов
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    dot = np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    return float(np.arctan2(cross, dot))


def heading_after_alignment(motion, gps, end):
    """курс на кадре end: начальный курс плюс все повороты по одометрии"""
    return initial_heading(motion, gps, end) + float(np.sum(motion[:end, 2]))


class FusionResult:
    """результат работы фильтра на заезде"""

    def __init__(self, states, sigma, decisions, status, counts, align_frame=None):
        self.states = states  # (N, 3): x, y, курс
        self.sigma = sigma  # (N,): оценка неопределённости положения, м
        self.decisions = decisions  # решение монитора по каждому кадру
        self.status = status  # состояние сигнала по каждому кадру
        self.counts = counts  # сколько раз принято каждое решение
        self.align_frame = align_frame  # кадр окончания начальной выставки


def run_fusion(motion, gps, timestamps, ekf_config=None, monitor_config=None):
    """EKF по всему заезду: прогноз по одометрии, коррекция по проверенному GPS. Первые ALIGN_S секунд — выставка: положение берётся только по GPS, курс определяется совмещением пути по одометрии с точками GPS. Потом стартует фильтр"""
    n = len(timestamps)
    start = alignment_frame(timestamps, motion, gps)
    gps_track = gps_only_track(gps, timestamps)
    monitor = GpsMonitor(monitor_config)
    ekf = None

    states = np.zeros((n, 3))
    sigma = np.zeros(n)
    decisions, status = [], []
    for k in range(n):
        # конец выставки: фильтр стартует из положения по GPS и найденного курса
        if k == start:
            ekf = PoseEKF(gps_track[k, 0], gps_track[k, 1], heading_after_alignment(motion, gps, k), ekf_config)
        elif ekf is not None:
            # прогноз по одометрии
            ekf.predict(*motion[k - 1])
        d2 = 0.0
        if ekf is not None and gps.valid[k]:
            # насколько измерение согласуется с прогнозом
            _, _, d2 = ekf.innovation(gps.xy[k], gps.reported_sigma[k])
        # монитор решает, использовать ли измерение
        decision = monitor.decide(timestamps[k], bool(gps.valid[k]), gps.reported_sigma[k], d2)
        if ekf is None:
            # во время выставки — положение по GPS
            states[k, :2], sigma[k] = gps_track[k], gps.reported_sigma[k]
        else:
            # принудительное принятие: сначала увеличиваем неопределённость положения
            if decision == "forced":
                ekf.inflate_position(np.sqrt(d2) * gps.reported_sigma[k])
            # коррекция по GPS
            if decision in ("accepted", "forced"):
                ekf.update(gps.xy[k], gps.reported_sigma[k])
            states[k], sigma[k] = ekf.state, ekf.position_sigma
        decisions.append(decision)
        status.append(monitor.status(timestamps[k]))
    return FusionResult(states, sigma, decisions, status, dict(monitor.counts), start)


def vo_only_track(motion, gps, timestamps):
    """только одометрия: после выставки по GPS положение только накапливается по камере"""
    start = alignment_frame(timestamps, motion, gps)
    track = gps_only_track(gps, timestamps)
    # выставка не закончилась — одометрию не с чего начать
    if start >= len(timestamps):
        return track
    states = integrate_motion(track[start], heading_after_alignment(motion, gps, start), motion[start:])
    track[start:] = states[:, :2]
    return track


def error_summary(errors, timestamps, scenario):
    """ошибка положения: по всему заезду и на интервалах сбоя"""
    summary = {"rmse_m": round(float(np.sqrt(np.mean(errors**2))), 2), "max_m": round(float(errors.max()), 2)}
    intervals = scenario.intervals()
    if intervals:
        start, end = min(i[0] for i in intervals), max(i[1] for i in intervals)
        # отдельно считаем ошибку на интервале сбоя
        inside = (timestamps >= start) & (timestamps < end)
        summary["fault_rmse_m"] = round(float(np.sqrt(np.mean(errors[inside] ** 2))), 2)
        summary["fault_max_m"] = round(float(errors[inside].max()), 2)
        summary["fault_end_m"] = round(float(errors[inside][-1]), 2)
    return summary


def compare_methods(reference_xy, timestamps, motion, gps, scenario, ekf_config=None, monitor_config=None):
    """три способа на одном сценарии. Возвращает траектории, ошибки и сводки"""
    # три способа получают одни и те же измерения и одну и ту же одометрию
    fusion = run_fusion(motion, gps, timestamps, ekf_config, monitor_config)
    tracks = {
        "gps_only": gps_only_track(gps, timestamps),
        "vo_only": vo_only_track(motion, gps, timestamps),
        "fusion": fusion.states[:, :2],
    }
    # ошибка каждого способа: расстояние до эталона в каждом кадре
    errors = {name: np.linalg.norm(track - reference_xy, axis=1) for name, track in tracks.items()}
    return {
        "scenario": scenario.name,
        "title": scenario.title,
        "tracks": tracks,
        "errors": errors,
        "summary": {name: error_summary(err, timestamps, scenario) for name, err in errors.items()},
        "fusion": fusion,
    }


# эксперимент «неустойчивый GPS»: сценарии сбоев на одном заезде

METRICS = ("rmse_m", "max_m", "fault_rmse_m", "fault_max_m", "fault_end_m", "heading_error_deg")


def heading_error(fusion, reference_yaw):
    """ошибка курса в конце начальной выставки по сравнению с эталоном, градусы"""
    k = fusion.align_frame
    if k is None or k >= len(reference_yaw):
        return None
    return round(float(np.degrees(abs(wrap_angle(fusion.states[k, 2] - reference_yaw[k])))), 2)


def run_scenario(scenario, reference_xy, reference_yaw, timestamps, motion, config, out_dir, label):
    """один сценарий сбоя: несколько повторов с разным шумом GPS. Возвращает результаты повторов"""
    gps_config = config["gps"]
    ekf_config = EkfConfig.from_dict(config.get("ekf"))
    monitor_config = MonitorConfig.from_dict(config.get("monitor"))
    runs = []
    for seed in range(int(gps_config["seeds"])):
        # измерения GPS с шумом этого повтора
        gps = simulate_gps(reference_xy, timestamps, scenario,
                           sigma=gps_config["sigma_m"], rate_hz=gps_config["rate_hz"], seed=seed)
        # три способа оценки положения
        result = compare_methods(reference_xy, timestamps, motion, gps, scenario, ekf_config, monitor_config)
        # проверка выставки: насколько найденный курс отличается от эталона
        result["summary"]["fusion"]["heading_error_deg"] = heading_error(result["fusion"], reference_yaw)
        runs.append(result)
        # график строится для первого повтора
        if seed == 0 and out_dir is not None:
            plot_gps_scenario(reference_xy, timestamps,
                              {METHODS[name]: track for name, track in result["tracks"].items()},
                              {METHODS[name]: err for name, err in result["errors"].items()},
                              gps.xy, scenario.intervals(),
                              title=f"{scenario.title}{', ' + label if label else ''}",
                              save_path=Path(out_dir) / f"{scenario.name}.png")
            plt.close("all")
    return runs


def table_rows(scenario, runs):
    """строки таблицы для сценария: по одной на способ, метрики усреднены по повторам"""
    rows = []
    for method in METHODS:
        row = {"scenario": scenario.name, "title": scenario.title, "method": method, "method_title": METHODS[method]}
        for metric in METRICS:
            values = [run["summary"][method][metric] for run in runs
                      if run["summary"][method].get(metric) is not None]
            row[metric] = round(float(np.mean(values)), 2) if values else None
        # для фильтра Калмана — сколько раз монитор принял каждое решение
        if method == "fusion":
            counts = runs[0]["fusion"].counts
            row["monitor"] = {key: int(np.mean([run["fusion"].counts[key] for run in runs])) for key in counts}
        rows.append(row)
    return rows


def run_gps_experiment(reference_poses, timestamps, vo_poses, config, out_dir=None, scenarios=None, label=""):
    """запускает все сценарии. Возвращает строки таблицы (по одной на сценарий и способ). reference_poses, vo_poses — (N, 4, 4) T_world_imu: эталон и одометрия; config — словарь с разделами gps, ekf, monitor"""
    # эталонные положения (только для подсчёта ошибки) и перемещения по одометрии
    reference_xy = reference_poses[:, :2, 3]
    reference_yaw = np.arctan2(reference_poses[:, 1, 0], reference_poses[:, 0, 0])
    motion = relative_motion_2d(vo_poses)
    # по умолчанию — стандартный набор сценариев
    if scenarios is None:
        scenarios = standard_scenarios(float(timestamps[-1] - timestamps[0]))

    rows = []
    for scenario in scenarios:
        runs = run_scenario(scenario, reference_xy, reference_yaw, timestamps, motion, config, out_dir, label)
        rows += table_rows(scenario, runs)

    # таблица сохраняется в файл
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {"label": label, "gps": config["gps"], "rows": rows}
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
