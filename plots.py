"""그래프 그리기. 모델 코드와 분리해 두었다.

plot_raw       : 전처리 전후 비교
plot_curves    : 실험 A 예측 곡선
plot_gradients : 실험 B 기울기 크기
"""
import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from data import FEATURES

# 한글 글꼴을 찾아서 쓴다.
for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
    if font in font_manager.get_font_names():
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#CBD5E1"})

LABELS = ["심박수 (bpm)", "RMSSD (ms)", "SDNN (ms)", "pNN50 (%)", "반응 시간 (ms)"]
MODELS = {  # 이름: (범례, 색)
    "last": ("직전값", "#AA721A"),
    "exp_decay": ("지수 감쇠", "#697C94"),
    "rnn": ("RNN", "#2354BD"),
    "lstm": ("LSTM", "#007966"),
    "rnn_no_time": ("RNN 시간 제외", "#9866DA"),
    "lstm_no_time": ("LSTM 시간 제외", "#C94362"),
}


# ───────────────────────── 전처리 전후 ─────────────────────────

def draw_signal(ax, frame, key, color, mark_bad_sensor):
    for _, part in frame.groupby("session"):
        t = part.offset_min
        if key == "rt_ms":
            ax.scatter(t, part[key], s=11, color=color)
        elif mark_bad_sensor and not part.sensor_ok.any():
            ax.axvspan(t.min(), t.max(), color="#FBE5D0")  # 센서 불량 세션은 주황 띠로
        else:
            ax.plot(t, part[key], lw=1, color=color)


def plot_raw(raw, device, reaction, out):
    """측정(run)마다 왼쪽은 전처리 전, 오른쪽은 전처리 후를 같은 축으로 그린다."""
    raw_device, raw_reaction = raw
    for i, (run, rows) in enumerate(device.groupby("run_id"), start=1):
        before = {"device": raw_device[raw_device.run_id == run],
                  "reaction": raw_reaction[raw_reaction.run_id == run]}
        after = {"device": rows, "reaction": reaction[reaction.run_id == run]}

        fig, axes = plt.subplots(5, 2, figsize=(16, 9), sharey="row", sharex=True)
        fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.1, hspace=.35, wspace=.22)
        for col, (title, frames, color) in enumerate([("전처리 전", before, "#365EB6"),
                                                      ("전처리 후", after, "#007B70")]):
            axes[0, col].set_title(f"{title}    {run}", loc="left")
            for j, (key, label) in enumerate(zip(FEATURES, LABELS)):
                ax = axes[j, col]
                frame = frames["reaction"] if key == "rt_ms" else frames["device"]
                draw_signal(ax, frame, key, color, mark_bad_sensor=col == 1)
                if rows.offset_min.min() < 0:
                    ax.axvline(0, ls="--", color="#8A6599", lw=1)  # 섭취 시각
                ax.set_ylabel(label)
                ax.grid(axis="y", alpha=.25)
            axes[-1, col].set_xlabel("섭취 기준 경과 시간 (분)")
        fig.text(.57, .016, "주황색은 센서 유효율 80% 미만인 구간입니다.")

        fig.savefig(out / f"run{i}_comparison.png", dpi=140)
        for col, name in enumerate(["before", "after"]):  # 왼쪽·오른쪽 절반만 따로 저장
            half = matplotlib.transforms.Bbox.from_bounds(8 * col, 0, 8, 9)
            fig.savefig(out / f"run{i}_{name}.png", dpi=140, bbox_inches=half)
        plt.close(fig)


# ───────────────────────── 실험 A ─────────────────────────

def plot_curves(out, title, times, delta, split, curves, band, late, controls):
    """그래프 3장: 변화량(curves), 기준까지 거리(decay), 경과 시간 입력 비교(ablation)."""
    n = len(delta)
    pages = [("curves", "기준 대비 변화량"), ("decay", "기준까지의 거리 |Δ|"),
             ("ablation", "경과 시간 입력 비교")]
    for mode, heading in pages:
        show = np.abs if mode == "decay" else np.asarray
        if mode == "ablation":
            names = [k for k in curves if k not in ("last", "exp_decay")]
        else:
            names = [k for k in curves if "no_time" not in k]

        fig, axes = plt.subplots(5, 2, figsize=(15, 10), sharex="col", sharey="row")
        fig.subplots_adjust(top=.84, bottom=.08, left=.08, right=.97, wspace=.06, hspace=.25)
        fig.suptitle(f"{heading}    ·    {title}", fontsize=16, x=.08, ha="left")
        axes[0, 0].set_title("한 단계 예측   ·   주황색은 검증 구간", loc="left")
        axes[0, 1].set_title("실측 세션 이후 외삽   ·   점은 추가 측정", loc="left")

        for j, (left, right) in enumerate(axes):
            # 배경: 검증 구간, 섭취 시각, 기준 범위
            left.set_ylabel(LABELS[j])
            left.axvspan((times[split - 1] + times[split]) / 2, 96, color="#FFF0DF")
            left.axvline(0, color="grey", ls=":")
            for ax in (left, right):
                if np.isfinite(band[j]):
                    ax.axhspan(0 if mode == "decay" else -band[j], band[j], alpha=.13,
                               color="#588AC5", label="기준 범위")
                ax.grid(axis="y", alpha=.2)

            # 실측 점: 왼쪽은 96분까지, 오른쪽은 저녁 추가 측정
            left.plot(times[:n], show(delta[:, j]), "ko", ms=4, label="실측", zorder=5)
            for s in late:
                right.plot(s["time"], show(s["delta"][j]), "ko", ms=5)
            for control in controls:
                for s in control.sessions:
                    ax = left if s.time <= 96 else right
                    ax.plot(s.time, show(s.values[j] - control.baseline[j]),
                            "x", color="#B34193", label="대조일")

            # 모델 곡선: 왼쪽은 한 단계 예측, 오른쪽은 외삽
            for name in names:
                label, color = MODELS[name]
                v = show(curves[name][:, j])
                no_time = "no_time" in name
                left.plot(times[:n], v[:n], "--" if no_time else "-",
                          color=color, label=label, marker=".", lw=1.5)
                right.plot(times[n:], v[n:], ":" if no_time else "--", color=color)

        axes[-1, 1].set_xticks(np.arange(100, times[-1] + 1, 50))
        for ax in axes[-1]:
            ax.set_xlabel("섭취 기준 경과 시간 (분)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        unique = dict(zip(labels, handles))  # 같은 이름의 범례는 한 번만
        fig.legend(unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(.07, .95),
                   ncol=7, frameon=False)
        fig.savefig(out / f"exp_a_{mode}.png", dpi=140)
        plt.close(fig)


# ───────────────────────── 실험 B ─────────────────────────

def plot_gradients(path, title, means, last, task, k, seeds):
    """과거로 거슬러 간 거리(초)에 따른 기울기 크기를 로그 축으로 그린다."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    fig.suptitle(f"{title}  |  입력 기울기 · 초기화 {seeds}회 평균")
    shortest = last[last >= 0].min()  # 이 거리부터는 긴 세션만 남는다.

    for ax, stage, label in zip(axes, ["before", "after"], ["학습 전", "학습 후"]):
        for name, color in [("RNN", "#365EB6"), ("LSTM", "#007B70")]:
            values = means[f"{name}_{stage}"]
            ax.semilogy(values.where(values > 0), color=color, label=name)
        if task == "lag":
            ax.axvline(k, ls="--", color="#AE6028", label=f"목표 {k}초")
        if shortest < last.max():
            ax.axvspan(shortest, last.max(), color="#E9EDF4", label="일부 세션만 남는 구간", zorder=0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0e}")
        ax.set(title=label, xlabel="마지막 유효 출력에서 과거로의 거리 (초)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    axes[0].set_ylabel(r"$\|\partial L_{last}/\partial x_t\|_2$  (로그 축)")
    fig.savefig(path, dpi=160)
    plt.close(fig)
