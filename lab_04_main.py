"""Моделювання мережі кліматичних сенсорів розумного будинку."""

from __future__ import annotations

import argparse
import configparser
import csv
import math
import random
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class SensorReading:
    timestamp: str
    temperature: float
    humidity: int
    pressure: int
    alert: bool = False


class Environment:
    """Один стан середовища для всіх сенсорів у процесі."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def configure(
        self, temperature: float, humidity: int, pressure: int, seed: int
    ) -> None:
        self._base = (temperature, humidity, pressure)
        self._rng = random.Random(seed)
        self._drift = (0.0, 0.0, 0.0)
        self._last_time = None

    def get_conditions(self, timestamp: datetime) -> tuple[float, float, float]:
        # Кеш спільного стану: кількість опитувань не змінює погодний процес.
        if timestamp == self._last_time:
            return self._conditions

        t, h, p = self._drift
        self._drift = (
            0.90 * t + self._rng.gauss(0, 0.4),
            0.85 * h + self._rng.gauss(0, 1.2),
            max(-1500.0, min(1500.0, 0.98 * p + self._rng.gauss(0, 5))),
        )
        t, h, p = self._drift
        hour = timestamp.hour + timestamp.minute / 60
        t_angle = math.tau * (hour - 15) / 24
        h_angle = math.tau * (hour - 5) / 24
        base_t, base_h, base_p = self._base
        self._conditions = (
            base_t + 6 * (0.85 * math.cos(t_angle) + 0.15 * math.cos(2 * t_angle)) + t,
            base_h + 15 * math.cos(h_angle) + h,
            base_p + 30 * math.cos(math.tau * hour / 12) + p,
        )
        self._last_time = timestamp
        return self._conditions


@dataclass(frozen=True)
class SensorSettings:
    id: str
    name: str
    lat: float
    lon: float
    kind: str
    alert_min: float
    alert_max: float


class AbstractSensor(ABC):
    def __init__(
        self, settings: SensorSettings, env: Environment, output: Path, seed: int
    ) -> None:
        self._id = settings.id
        self._name = settings.name
        self._lat = settings.lat
        self._lon = settings.lon
        self._env = env
        self._rng = random.Random(f"{seed}:{self.id}")
        self._path = output / f"sensor_{self.id}.csv"
        self._observers: list[Callable[[SensorReading], None]] = []

    def subscribe(self, observer: Callable[[SensorReading], None]) -> None:
        self._observers.append(observer)

    def _publish(self, reading: SensorReading) -> SensorReading:
        for observer in self._observers:
            observer(reading)
        return reading

    @property
    def id(self) -> str:
        return self._id

    @property
    def name(self) -> str:
        return self._name

    @property
    def coordinates(self) -> tuple[float, float]:
        return self._lat, self._lon

    @abstractmethod
    def _init_csv(self) -> None:
        """Створити CSV із заголовком."""

    @abstractmethod
    def read(self, timestamp: datetime) -> SensorReading:
        """Згенерувати одне вимірювання."""

    @abstractmethod
    def save(self, reading: SensorReading) -> None:
        """Записати вимірювання."""

    def __str__(self) -> str:
        return f"Сенсор «{self.name}», координати {self.coordinates}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.id!r}, name={self.name!r})"


class StandardClimateSensor(AbstractSensor):
    _columns = ("timestamp", "temperature", "humidity", "pressure")

    def _init_csv(self) -> None:
        # Виключне створення оберігає CSV попередніх запусків.
        with self._path.open("x", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow(self._columns)

    def _read_climate(self, timestamp: datetime) -> SensorReading:
        temperature, humidity, pressure = self._env.get_conditions(timestamp)
        return SensorReading(
            timestamp.isoformat(timespec="minutes"),
            round(temperature + self._rng.gauss(0, 0.35), 1),
            max(0, min(100, round(humidity + self._rng.gauss(0, 1.1)))),
            round(pressure + self._rng.gauss(0, 4)),
        )

    def read(self, timestamp: datetime) -> SensorReading:
        return self._publish(self._read_climate(timestamp))

    def _append(self, values: tuple) -> None:
        with self._path.open("a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow(values)

    @staticmethod
    def _values(reading: SensorReading) -> tuple[str, float, int, int]:
        return reading.timestamp, reading.temperature, reading.humidity, reading.pressure

    def save(self, reading: SensorReading) -> None:
        self._append(self._values(reading))


class SmartAlertSensor(StandardClimateSensor):
    _columns = (*StandardClimateSensor._columns, "alert")

    def __init__(
        self, settings: SensorSettings, env: Environment, output: Path, seed: int
    ) -> None:
        super().__init__(settings, env, output, seed)
        self._alert_min = settings.alert_min
        self._alert_max = settings.alert_max

    def read(self, timestamp: datetime) -> SensorReading:
        # Підписники отримують готовий запис із прапорцем тривоги рівно один раз.
        reading = super()._read_climate(timestamp)
        alert = not self._alert_min <= reading.temperature <= self._alert_max
        return self._publish(replace(reading, alert=alert))

    def save(self, reading: SensorReading) -> None:
        self._append((*self._values(reading), "YES" if reading.alert else "NO"))


class SensorFactory:
    _types = {"standard": StandardClimateSensor, "smart": SmartAlertSensor}

    @classmethod
    def create(
        cls, settings: SensorSettings, env: Environment, output: Path, seed: int
    ) -> AbstractSensor:
        return cls._types[settings.kind](settings, env, output, seed)


@dataclass(frozen=True)
class SimulationSettings:
    start: datetime
    end: datetime
    step: timedelta
    seed: int
    environment: tuple[float, int, int]
    sensors: tuple[SensorSettings, ...]

    @classmethod
    def load(cls, path: Path) -> SimulationSettings:
        config = configparser.ConfigParser(interpolation=None)
        with path.open(encoding="utf-8-sig") as file:
            config.read_file(file)
        env = config["environment"]
        sim = config["simulation"]
        temperature = env.getfloat("base_temperature")
        humidity = env.getint("base_humidity")
        pressure = env.getint("base_pressure")
        if not math.isfinite(temperature) or not 0 <= humidity <= 100 or pressure <= 0:
            raise ValueError("Некоректні базові параметри середовища")
        start = datetime.fromisoformat(sim["start"])
        end = datetime.fromisoformat(sim["end"])
        if any(dt.tzinfo or dt.second or dt.microsecond for dt in (start, end)):
            raise ValueError("Вкажіть локальні дати й час із точністю до хвилини")
        if end <= start:
            raise ValueError("Час завершення має бути пізнішим за початок")
        frequency = sim.getint("frequency")
        if frequency <= 0 or 60 % frequency:
            raise ValueError("Частота має бути додатним дільником 60")

        sensors = []
        for section in config.sections():
            if not section.startswith("sensor"):
                continue
            if not section.removeprefix("sensor").isdigit():
                raise ValueError(f"Некоректна назва секції [{section}]")
            options = config[section]
            kind = options.get("type", "standard").strip().lower()
            if kind not in SensorFactory._types:
                raise ValueError(f"[{section}] невідомий тип {kind!r}")
            lat, lon = options.getfloat("lat"), options.getfloat("lon")
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError(f"[{section}] некоректні координати")
            low = options.getfloat("alert_min", fallback=env.getfloat("alert_min", 18))
            high = options.getfloat("alert_max", fallback=env.getfloat("alert_max", 26))
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"[{section}] очікується alert_min < alert_max")
            sensors.append(
                SensorSettings(
                    section, options.get("name", section).strip() or section,
                    lat, lon, kind, low, high,
                )
            )
        if not sensors:
            raise ValueError("Додайте хоча б одну секцію [sensor1]")
        return cls(
            start, end, timedelta(minutes=60 // frequency), sim.getint("seed", 724),
            (temperature, humidity, pressure), tuple(sensors),
        )


class CentralHub:
    """Спостерігач, який накопичує вимірювання всієї мережі."""

    def __init__(self) -> None:
        self._temperatures: list[float] = []

    def on_reading(self, reading: SensorReading) -> None:
        self._temperatures.append(reading.temperature)

    def summary(self) -> tuple[float, float, float]:
        return mean(self._temperatures), min(self._temperatures), max(self._temperatures)

    def print_summary(self) -> None:
        average, minimum, maximum = self.summary()
        print(f"CentralHub отримав {len(self._temperatures)} вимірювань.")
        print(f"Температура мережі: середня {average:.2f} °C, "
              f"мінімальна {minimum:.1f} °C, максимальна {maximum:.1f} °C.")


class Simulation:
    def __init__(self, settings: SimulationSettings, output: Path) -> None:
        self.settings = settings
        self.output = output

    def run(self) -> tuple[int, int]:
        settings = self.settings
        env = Environment()
        env.configure(*settings.environment, settings.seed)
        self.output.mkdir(parents=True, exist_ok=True)
        occupied = [self.output / f"sensor_{spec.id}.csv" for spec in settings.sensors]
        if any(path.exists() for path in occupied):
            raise FileExistsError(f"У {self.output} вже є CSV. Виберіть інший --output")
        sensors = [
            SensorFactory.create(spec, env, self.output, settings.seed)
            for spec in settings.sensors
        ]
        hub = CentralHub()
        for sensor in sensors:
            sensor.subscribe(hub.on_reading)
            sensor._init_csv()
            print(f"{sensor!r} → {sensor}")

        timestamp = settings.start
        steps = alerts = 0
        # Права межа виключена: 24 години з кроком 60 хв дають 24 вимірювання.
        while timestamp < settings.end:
            for sensor in sensors:
                reading = sensor.read(timestamp)
                sensor.save(reading)
                alerts += reading.alert
            timestamp += settings.step
            steps += 1
        print(f"Сенсорів: {len(sensors)}. Кроків: {steps}. Записів: {steps * len(sensors)}.")
        print(f"Температурних тривог: {alerts}. CSV збережено у {self.output}.")
        hub.print_summary()
        return steps, alerts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.ini"))
    parser.add_argument("--output", type=Path, default=Path("sensor_data"))
    args = parser.parse_args()
    try:
        Simulation(SimulationSettings.load(args.config), args.output).run()
    except (OSError, ValueError, KeyError, configparser.Error) as error:
        print(f"Помилка симуляції: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
