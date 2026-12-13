"""Пайплайн для анализа вариабельности сердечного ритма.

Читает RR-интервалы из CSV-файлов, фильтрует их и рассчитывает показатели
вариабельности. Сохраняет графики для каждой записи и общую сводку в CSV.
"""

from __future__ import annotations
from functools import partial

import math
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd

from pathlib import Path

import matplotlib.pyplot as plt
import nolds
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

MIN_RR_INTERVAL_MS = 300
MAX_RR_INTERVAL_MS = 2000
MAX_RELATIVE_RR_CHANGE = 0.2
FIXED_MODE_MS = 975.0
RR_HISTOGRAM_BIN_WIDTH_MS = 50
RR_HISTOGRAM_BIN_EDGES_MS = range(400, 1300, RR_HISTOGRAM_BIN_WIDTH_MS)
ULF_VLF_BOUNDARY = 0.015
VLF_LF_BOUNDARY = 0.04
LF_HF_BOUNDARY = 0.15
HF_UPPER_BOUNDARY = 0.4
SDNN_LOW_THRESHOLD = 70
SDNN_NORMAL_THRESHOLD = 100
TENSION_THRESHOLD = 35
RELAXATION_THRESHOLD = 30


@dataclass(kw_only=True)
class RRSummary:
    """Store summary metrics for one RR recording."""

    subject: str
    mean: float
    sdnn: float
    rmssd: float
    stress_index: float
    lf_hf: float
    hurst: float
    state: str


def load_rr_intervals(input_path: Path) -> pd.Series[float]:
    """Read finite numeric RR intervals in milliseconds from a CSV file."""
    try:
        raw_intervals = pd.read_csv(input_path, header=None)[0]
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise ValueError(f"Не удалось прочитать CSV: {exc}") from exc

    try:
        intervals = pd.to_numeric(raw_intervals, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"В колонке RR есть нечисловое значение: {exc}") from exc

    if not np.isfinite(intervals).all():
        raise ValueError("В колонке RR есть пропуски или бесконечные значения")

    return intervals


def filter_rr_intervals(raw_rr_intervals: pd.Series[float]) -> pd.DataFrame:
    """Removes outliers and extrasystoles."""
    clean = [
        interval
        for interval in raw_rr_intervals
        if MIN_RR_INTERVAL_MS <= interval <= MAX_RR_INTERVAL_MS
    ]
    print("Удалено выбросов: ", raw_rr_intervals.size - len(clean))

    filtered = [clean[0]]
    for i in range(1, len(clean)):
        if abs(clean[i] - filtered[-1]) / filtered[-1] < MAX_RELATIVE_RR_CHANGE:
            filtered.append(clean[i])
    print("Удалено экстрасистол: ", len(clean) - len(filtered))

    return pd.DataFrame(filtered)


def calculate_basic_rr_metrics(
    filtered_rr_intervals_df: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """Calculate mean, SDNN, CV, RMSSD."""
    mean_rr = filtered_rr_intervals_df[0].mean()
    print("Среднее значение: ", np.round(mean_rr, 2))

    sdnn = 0.0
    for i in filtered_rr_intervals_df[0]:
        sdnn += math.pow(i - mean_rr, 2)

    sdnn = math.sqrt(sdnn / (filtered_rr_intervals_df[0].size - 1))
    print("Среднеквадратическое отклонение SDNN: ", np.round(sdnn, 2))

    cv = sdnn / mean_rr * 100
    print("Коэффициент вариации: ", np.round(cv, 2), "%")

    rmssd = 0.0
    for i in range(filtered_rr_intervals_df[0].size - 1):
        rmssd += math.pow(filtered_rr_intervals_df[0][i] - filtered_rr_intervals_df[0][i + 1], 2)

    rmssd = math.sqrt(rmssd / (filtered_rr_intervals_df[0].size - 1))
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(rmssd, 2))
    return mean_rr, sdnn, cv, rmssd


def calculate_rr_histogram(
    filtered_rr_intervals_df: pd.DataFrame,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Count RR intervals in each histogram bin."""
    bin_counts, _ = np.histogram(
        filtered_rr_intervals_df[0],
        bins=RR_HISTOGRAM_BIN_EDGES_MS,
    )
    return bin_counts.astype(np.float64)


def save_rr_histogram(
    bin_counts: np.ndarray[tuple[int], np.dtype[np.float64]],
    output_path: str | Path,
) -> None:
    """Save a plot of the RR histogram."""
    fig, ax = plt.subplots(figsize=(20, 8))
    ax.bar(
        RR_HISTOGRAM_BIN_EDGES_MS[:-1],
        bin_counts,
        width=RR_HISTOGRAM_BIN_WIDTH_MS,
        align="edge",
    )
    fig.savefig(output_path)
    plt.close(fig)


def calculate_stress_index(
    bin_counts: np.ndarray[tuple[int], np.dtype[np.float64]],
    filtered_rr_intervals_df: pd.DataFrame,
) -> float:
    """Estimates the stress index using a fixed mode of 975 ms."""
    modal_bin_percent = max(bin_counts) / filtered_rr_intervals_df[0].size * 100
    print("Амплитуда моды: ", np.round(modal_bin_percent, 4))
    print("Мода: ", FIXED_MODE_MS)

    mxdmn = 0

    for interval in bin_counts:
        if interval != 0:
            mxdmn += RR_HISTOGRAM_BIN_WIDTH_MS

    print("Вариационный размах: ", np.round(mxdmn, 2))

    stress_in = modal_bin_percent / (2 * FIXED_MODE_MS * mxdmn) * 1_000_000
    print("Индекс напряжения регуляторных систем: ", np.round(stress_in, 2))
    return stress_in


def acf_plot(filtered_rr_intervals_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save autocorrelation plot."""
    _fig, ax = plt.subplots(1, figsize=(60, 30))
    x = filtered_rr_intervals_df[0] - filtered_rr_intervals_df[0].mean()
    acf = np.correlate(x, x, mode="full")[x.size - 1 :] / np.sum(x**2)
    ax.stem(range(129), acf[:129])
    plt.savefig(output_path)
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))


def scatter_plot(filtered_rr_intervals_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save scatter plot."""
    x_data = filtered_rr_intervals_df.iloc[:299]
    y_data = filtered_rr_intervals_df.iloc[1:300]

    plt.figure(figsize=(20, 8))
    plt.xlim(400, 1300)
    plt.ylim(400, 1300)
    plt.scatter(x_data, y_data)

    x1 = range(400, 1300, 1)
    y1 = range(400, 1300, 1)
    plt.plot(x1, y1)

    ax = plt.gca()

    center = (975.0, 975.0)

    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(output_path)
    plt.close()


def calculate_rr_time_axis(filtered_rr_intervals: pd.Series[float]) -> list[float]:
    """Return the start time of each RR interval in seconds."""
    time_s = []
    elapsed_ms = 0.0

    for rr_interval_ms in filtered_rr_intervals:
        time_s.append(elapsed_ms / 1_000_000)
        elapsed_ms += rr_interval_ms

    return time_s


def rhythmogram_plot(
    filtered_rr_intervals: pd.Series[float],
    time_s: list[float],
    output_path: str | Path,
) -> None:
    """Save the rhythmogram."""
    fig, ax = plt.subplots(figsize=(20, 8))
    ax.scatter(time_s, filtered_rr_intervals)
    ax.plot(time_s, filtered_rr_intervals)
    ax.set_title("Кардиоритмограмма")
    fig.savefig(output_path)
    plt.close(fig)


def pulsogram_plot(
    filtered_rr_intervals: pd.Series[float], time_s: list[float], output_path: str | Path
) -> None:
    """Saves the pulsogram."""
    xnew = np.arange(0, time_s[len(time_s) - 1], 3)

    f2 = CubicSpline(time_s, filtered_rr_intervals)
    ynew = f2(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig(output_path)
    plt.close()

def calculate_band_powers(
    frequencies: np.ndarray,
    fft_values: np.ndarray,
) -> tuple[float, float, float, float]:
    """Sum spectral power in the HF, LF, VLF, and ULF bands."""
    spectral_power = np.abs(np.power(fft_values, 2))
    hf = lf = vlf = ulf = 0

    for frequency, power in zip(frequencies, spectral_power, strict=True):
        if LF_HF_BOUNDARY <= frequency < HF_UPPER_BOUNDARY:
            hf += power
        if VLF_LF_BOUNDARY <= frequency < LF_HF_BOUNDARY:
            lf += power
        if ULF_VLF_BOUNDARY <= frequency < VLF_LF_BOUNDARY:
            vlf += power
        if 0 <= frequency <= ULF_VLF_BOUNDARY:
            ulf += power

    return hf, lf, vlf, ulf

def calculate_rr_spectrum(
    filtered_rr_intervals: pd.Series[float],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.complex128]],
]:
    """Compute the FFT of the normalized RR intervals."""
    centered_rr = filtered_rr_intervals - filtered_rr_intervals.mean()
    fft_values = np.fft.fft(centered_rr / filtered_rr_intervals.max())
    frequencies = np.fft.fftfreq(len(filtered_rr_intervals))
    return frequencies, fft_values


def calculate_lf_hf(
    frequencies: np.ndarray[tuple[int], np.dtype[np.float64]],
    fft_values: np.ndarray[tuple[int], np.dtype[np.complex128]],
) -> tuple[float, float]:
    """Calculate LF and HF band powers from the RR spectrum."""
    hf, lf, vlf, ulf = calculate_band_powers(frequencies, fft_values)
    total_band_power = hf + lf + vlf + ulf

    print(np.round(total_band_power, 2))
    print("Высокочастотный диапазон: ", np.round(hf / total_band_power, 2))
    print("Низкочастотный диапазон: ", np.round(lf / total_band_power, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf / total_band_power, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf / total_band_power, 2))

    print("Индекс централизации: ", np.round((vlf + lf) / hf, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf / hf, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf / vlf, 2))
    return lf, hf

def save_rr_spectrum(
    frequencies: np.ndarray[tuple[int], np.dtype[np.float64]],
    fft_values: np.ndarray[tuple[int], np.dtype[np.complex128]],
    output_path: str | Path,
) -> None:
    """Save a plot of the RR spectrum."""
    half = len(frequencies) // 2
    plot_power = 2 * np.abs(np.power(fft_values[:half], 2))

    fig, ax = plt.subplots(figsize=(20, 8))
    ax.plot(frequencies[:half], plot_power)
    fig.savefig(output_path)
    plt.close(fig)


def calculation_hurst_exponent(filtered_rr_intervals: pd.Series[float]) -> float:
    """Estimates the Hurst exponent of the RR."""
    hurst_exponent = nolds.hurst_rs(filtered_rr_intervals, fit="poly")
    print("Индекс Херста: ", np.round(hurst_exponent, 2))
    return float(hurst_exponent)


def calculation_fluctuation(filtered_rr_intervals: pd.Series[float]) -> None:
    """Estimates fluctuation of the RR."""
    fluctuation = nolds.dfa(filtered_rr_intervals, fit_exp="poly")
    print("Показатель флуктуации a", np.round(fluctuation, 2))


def state_definition(sdnn: float, stress_in: float) -> tuple[str, str | None]:
    """Returns a state label based on SDNN and stress-index thresholds."""
    if sdnn < SDNN_LOW_THRESHOLD:
        variability = "сниженная вариабельность"
    elif sdnn < SDNN_NORMAL_THRESHOLD:
        variability = "нормальная вариабельность"
    else:
        variability = "повышенная вариабельность"

    stress_state = None
    if stress_in > TENSION_THRESHOLD:
        stress_state = "напряжение"
    elif stress_in < RELAXATION_THRESHOLD:
        stress_state = "расслабление"

    return variability, stress_state


def save_summary(summary: pd.DataFrame, output_path: str | Path) -> None:
    """RR summary parameters processing."""
    summary.to_csv(output_path, index=False)
    print("=====  Сводка  =====")
    print(summary.to_string())


def run() -> None:
    """Orchestrates all analysis."""
    files = sorted(Path("hrv", "data").glob("*.csv"))
    Path("output").mkdir(parents=True, exist_ok=True)

    results: list[RRSummary] = []

    for raw_file in files:
        print("=====", raw_file, "=====")
        try:
            raw_rr_intervals = load_rr_intervals(raw_file)
        except ValueError as exc:
            print(f"Пропускаю {raw_file}: {exc}")
            continue

        print("Прочитано интервалов: ", raw_rr_intervals.size)
        filtered_rr_intervals_df = filter_rr_intervals(raw_rr_intervals)
        mean_rr, sdnn, _cv, rmssd = calculate_basic_rr_metrics(filtered_rr_intervals_df)

        plots = {
            name: partial(save_plot, output_path=f"output/hrv_{name}_{raw_file.stem}.png")
            for name, save_plot in (
                ("hist", save_rr_histogram),
                ("acf", acf_plot),
                ("scatter", scatter_plot),
                ("rhythmogram", rhythmogram_plot),
                ("pulsogram", pulsogram_plot),
                ("spectrum", save_rr_spectrum),
            )
        }

        bin_counts = calculate_rr_histogram(filtered_rr_intervals_df)
        plots["hist"](bin_counts)
        stress_in = calculate_stress_index(bin_counts, filtered_rr_intervals_df)

        plots["acf"](filtered_rr_intervals_df)
        plots["scatter"](filtered_rr_intervals_df)

        filtered_rr_intervals = filtered_rr_intervals_df[0]
        time_s = calculate_rr_time_axis(filtered_rr_intervals)
        plots["rhythmogram"](filtered_rr_intervals, time_s)
        plots["pulsogram"](filtered_rr_intervals, time_s)

        frequencies, fft_values = calculate_rr_spectrum(filtered_rr_intervals)
        plots["spectrum"](frequencies, fft_values)
        lf, hf = calculate_lf_hf(frequencies, fft_values)

        hurst_exponent = calculation_hurst_exponent(filtered_rr_intervals)
        calculation_fluctuation(filtered_rr_intervals)
        variability, stress_state = state_definition(sdnn, stress_in)
        state = f"{variability}, {stress_state}" if stress_state is not None else variability
        print("Состояние:", state)

        result = RRSummary(
            subject=raw_file.stem,
            mean=np.round(mean_rr, 2),
            sdnn=np.round(sdnn, 2),
            rmssd=np.round(rmssd, 2),
            stress_index=np.round(stress_in, 2),
            lf_hf=np.round(lf / hf, 2),
            hurst=np.round(hurst_exponent, 2),
            state=state,
        )
        results.append(result)

    summary = pd.DataFrame([vars(result) for result in results])
    save_summary(summary, Path("output/hrv_summary.csv"))


if __name__ == "__main__":
    run()
