import math
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from glob import glob

import matplotlib.pyplot as plt
import nolds
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

files = glob("./hrv/data/*.csv")
os.makedirs("output", exist_ok=True)

names = []
means = []
sdnns = []
rmssds = []
stress = []
lfhf = []
hurst = []
states = []

MIN_RR_INTERVAL_MS = 300
MAX_RR_INTERVAL_MS = 2000
MAX_RELATIVE_RR_CHANGE = 0.2
ULF_VLF_BOUNDARY = 0.015
VLF_LF_BOUNDARY = 0.04
LF_HF_BOUNDARY = 0.15
HF_UPPER_BOUNDARY = 0.4
SDNN_LOW_THRESHOLD = 70
SDNN_NORMAL_THRESHOLD = 100
TENSION_THRESHOLD = 35
RELAXATION_THRESHOLD = 30

def filter_rr_intervals(raw_rr_intervals):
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

    filtered_rr_intervals = pd.DataFrame(filtered)
    return filtered_rr_intervals

for f in files:
    print("=====", f, "=====")
    try:
        raw_rr_intervals = pd.read_csv(f, header=None)[0]
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        print(f"Не удалось прочитать файл {f} ({exc})")
        continue
    print("Прочитано интервалов: ", raw_rr_intervals.size)

    filtered_rr_intervals = filter_rr_intervals(raw_rr_intervals)

    M = filtered_rr_intervals[0].mean()
    print("Среднее значение: ", np.round(M, 2))

    SDNN = 0.0
    for i in filtered_rr_intervals[0]:
        SDNN += math.pow(i - M, 2)

    SDNN = math.sqrt(SDNN / (filtered_rr_intervals[0].size - 1))
    print("Среднеквадратическое отклонение SDNN: ", np.round(SDNN, 2))

    CV = SDNN / M * 100
    print("Коэффициент вариации: ", np.round(CV, 2), "%")

    RMSSD = 0.0
    for i in range(filtered_rr_intervals[0].size - 1):
        RMSSD += math.pow(filtered_rr_intervals[0][i] - filtered_rr_intervals[0][i + 1], 2)

    RMSSD = math.sqrt(RMSSD / (filtered_rr_intervals[0].size - 1))
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(RMSSD, 2))

    plt.figure(figsize=(20, 8))
    data = plt.hist(filtered_rr_intervals[0], bins=range(400, 1300, 50))
    plt.savefig("output/hrv_hist_" + f[-14:-4] + ".png")
    plt.close()

    Am0 = max(data[0]) / filtered_rr_intervals[0].size * 100
    print("Амплитуда моды: ", np.round(Am0, 4))

    M0 = (950 + 1000) / 2.0
    print("Мода: ", M0)

    MxDMn = 0

    for interval in data[0]:
        if interval != 0:
            MxDMn += 50

    print("Вариационный размах: ", np.round(MxDMn, 2))

    IN = Am0 / (2 * M0 * MxDMn) * 1000000
    print("Индекс напряжения регуляторных систем: ", np.round(IN, 2))

    fig, ax = plt.subplots(1, figsize=(60, 30))
    x = filtered_rr_intervals[0] - filtered_rr_intervals[0].mean()
    acf = np.correlate(x, x, mode="full")[x.size - 1 :] / np.sum(x**2)
    ax.stem(range(129), acf[:129])
    plt.savefig("output/hrv_acf_" + f[-14:-4] + ".png")
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))

    x_data = filtered_rr_intervals.iloc[:299]
    y_data = filtered_rr_intervals.iloc[1:300]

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
    plt.savefig("output/hrv_scatter_" + f[-14:-4] + ".png")
    plt.close()

    rr_interval = filtered_rr_intervals[0]

    time_s = []
    current_time_stamp = 0

    for record in rr_interval:
        time_s.append(current_time_stamp / 1000)
        current_time_stamp += record

    plt.figure(figsize=(20, 8))
    plt.scatter(time_s, rr_interval)
    plt.plot(time_s, rr_interval)
    plt.title("Кардиоритмограмма")
    plt.savefig("output/hrv_rhythmogram_" + f[-14:-4] + ".png")
    plt.close()

    xnew = np.arange(0, time_s[len(time_s) - 1], 3)

    f2 = CubicSpline(time_s, rr_interval)
    ynew = f2(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig("output/hrv_pulsogram_" + f[-14:-4] + ".png")
    plt.close()

    f_data = np.fft.fft((rr_interval - rr_interval.mean()) / rr_interval.max())
    frequancy = np.fft.fftfreq(rr_interval.shape[-1])

    cutted_data = frequancy[0 : len(frequancy) // 2]
    f_data_filtered = f_data[0 : len(f_data) // 2]

    f_data_normalised = 2 * np.abs(np.power(f_data_filtered, 2))

    plt.figure(figsize=(20, 8))
    plt.plot(cutted_data, f_data_normalised)
    plt.savefig("output/hrv_spectrum_" + f[-14:-4] + ".png")
    plt.close()

    spectral_power = np.abs(np.power(f_data, 2))

    hf = 0
    for i in range(len(frequancy)):
        if frequancy[i] >= LF_HF_BOUNDARY and frequancy[i] < HF_UPPER_BOUNDARY:
            hf += spectral_power[i]

    lf = 0
    for i in range(len(frequancy)):
        if frequancy[i] >= VLF_LF_BOUNDARY and frequancy[i] < LF_HF_BOUNDARY:
            lf += spectral_power[i]

    vlf = 0
    for i in range(len(frequancy)):
        if frequancy[i] >= ULF_VLF_BOUNDARY and frequancy[i] < VLF_LF_BOUNDARY:
            vlf += spectral_power[i]

    ulf = 0
    for i in range(len(frequancy)):
        if frequancy[i] >= 0 and frequancy[i] <= ULF_VLF_BOUNDARY:
            ulf += spectral_power[i]

    total_band_power = hf + lf + vlf + ulf
    print(np.round(total_band_power, 2))

    print("Высокочастотный диапазон: ", np.round(hf / total_band_power, 2))
    print("Низкочастотный диапазон: ", np.round(lf / total_band_power, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf / total_band_power, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf / total_band_power, 2))

    print("Индекс централизации: ", np.round((vlf + lf) / hf, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf / hf, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf / vlf, 2))

    hurst_exponent = nolds.hurst_rs(filtered_rr_intervals[0], fit="poly")
    print("Индекс Херста: ", np.round(hurst_exponent, 2))

    fluctuation = nolds.dfa(filtered_rr_intervals[0], fit_exp="poly")

    print("Показатель флуктуации a", np.round(fluctuation, 2))

    if SDNN < SDNN_LOW_THRESHOLD:
        state = "сниженная вариабельность"
    elif SDNN < SDNN_NORMAL_THRESHOLD:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"

    if IN > TENSION_THRESHOLD:
        state = state + ", напряжение"
    elif IN < RELAXATION_THRESHOLD:
        state = state + ", расслабление"
    print("Состояние: ", state)

    names.append(f[-14:-4])
    means.append(np.round(M, 2))
    sdnns.append(np.round(SDNN, 2))
    rmssds.append(np.round(RMSSD, 2))
    stress.append(np.round(IN, 2))
    lfhf.append(np.round(lf / hf, 2))
    hurst.append(np.round(hurst_exponent, 2))
    states.append(state)

summary = pd.DataFrame(
    {
        "subject": names,
        "mean": means,
        "sdnn": sdnns,
        "rmssd": rmssds,
        "stress_index": stress,
        "lf_hf": lfhf,
        "hurst": hurst,
        "state": states,
    }
)
summary.to_csv("output/hrv_summary.csv", index=False)
print("=====  Сводка  =====")
print(summary.to_string())
