"""Побудова графіків мікроклімату за CSV-файлами сенсорів."""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path


def plot_results(data_dir: Path, output: Path, show: bool) -> None:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    files = sorted(data_dir.glob("sensor_*.csv"))
    if not files:
        raise ValueError(f"У {data_dir} немає файлів sensor_*.csv")

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 7.2), sharex=True, constrained_layout=True
    )
    metrics = (
        ("temperature", "Температура, °C", float),
        ("humidity", "Вологість, %", int),
        ("pressure", "Атмосферний тиск, Па", int),
    )
    alert_label = "Температурна тривога"
    dates = set()
    first_times, last_times = [], []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"Файл {path.name} не містить даних")
        times = [datetime.fromisoformat(row["timestamp"]) for row in rows]
        dates.update(value.date() for value in times)
        first_times.append(min(times))
        last_times.append(max(times))
        for axis, (key, ylabel, convert) in zip(axes, metrics):
            values = [convert(row[key]) for row in rows]
            axis.plot(times, values, label=path.stem.removeprefix("sensor_"), lw=1.35)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
        alerts = [i for i, row in enumerate(rows) if row.get("alert") == "YES"]
        if alerts:
            axes[0].scatter(
                [times[i] for i in alerts], [float(rows[i]["temperature"]) for i in alerts],
                color="#b91c1c", marker="x", s=40, label=alert_label, zorder=5,
            )
            alert_label = "_nolegend_"

    axes[0].set_title("Мікроклімат розумного будинку")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), title="Сенсори")
    axes[-1].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    if min(first_times) < max(last_times):
        pad = (max(last_times) - min(first_times)) * 0.01
        axes[-1].set_xlim(min(first_times) - pad, max(last_times) + pad)
    if len(dates) == 1:
        axes[-1].set_xlabel(f"Час, {min(dates):%d.%m.%Y}")
    else:
        axes[-1].set_xlabel("Дата й час")
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
        axes[-1].tick_params(axis="x", labelrotation=20)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190)
    print(f"Графіки збережено у {output}.")
    if show:
        plt.show()
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("sensor_data"))
    parser.add_argument("--output", type=Path, default=Path("sim_results.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    try:
        plot_results(args.data, args.output, args.show)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Помилка побудови графіків: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
