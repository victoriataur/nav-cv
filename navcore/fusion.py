"""объединение одометрии и GPS: фильтр Калмана, три способа оценки положения, эксперимент"""

import numpy as np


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
        self.k_forward = k_forward            # ошибка шага вдоль движения, доля от шага
        self.k_lateral = k_lateral               # ошибка шага поперёк движения, доля от шага
        self.sigma_step_m = sigma_step_m          # постоянная составляющая ошибки шага, м
        self.sigma_theta_deg = sigma_theta_deg        # ошибка поворота за шаг, градусы
        self.init_sigma_xy_m = init_sigma_xy_m        # начальная неопределённость положения, м
        self.init_sigma_theta_deg = init_sigma_theta_deg     # начальная неопределённость курса, градусы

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
        # F - как ошибка состояния переходит на следующий шаг (производные модели)
        F = np.array([[1.0, 0.0, -s * dx - c * dy], [0.0, 1.0, c * dx - s * dy], [0.0, 0.0, 1.0]])
        # G -  поворот ошибки одометрии из системы автомобиля в мир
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
        # неопределённость после измерения уменьшается (форма Джозефа - устойчивая к ошибкам округления)
        I_KH = np.eye(3) - K @ H_POSITION
        R = np.eye(2) * sigma**2
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return d2

    def inflate_position(self, sigma):
        """увеличивает неопределённость положения (перед принудительным захватом GPS)"""
        self.P[0, 0] += sigma**2
        self.P[1, 1] += sigma**2
