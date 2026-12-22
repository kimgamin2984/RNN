"""데이터 준비.

1. preprocess : 원본 CSV에서 이상값을 표시하고 processed/ 폴더에 저장한다.
2. read_days  : 전처리본을 날짜별로 나누고, 실험 A(세션 평균)와 B(1초 평균) 입력을 만든다.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEY = ["run_id", "tag", "intake_hhmm", "session"]   # 한 세션을 구분하는 열
SIGNALS = ["bpm", "rmssd", "sdnn", "pnn50"]         # 센서에서 나오는 생체 신호
FEATURES = SIGNALS + ["rt_ms"]                      # 반응 시간까지 포함한 지표 5개
FILTER_RULE = ("40 ≤ bpm ≤ 180, 결측·범위 오류·HRV 3개 동시 0·박동 수 5초 이상 정지 제외. "
               "반응은 ok이면서 양수인 값만 사용. A에서 유효율 80% 미만인 세션의 생체 평균 제외.")


@dataclass
class Session:
    time: float            # 세션 시작 시각 (섭취 기준 분)
    values: np.ndarray     # 실험 A용: 지표 5개의 세션 평균
    seconds: np.ndarray    # 실험 B용: 1초 평균 (초 수 × 생체 신호 4개)


@dataclass
class Day:
    name: str
    control: bool          # 대조일(카페인 없음)이면 True
    sessions: list         # Session 목록, 시간순
    baseline: np.ndarray   # 섭취 전 중앙값 (지표 5개)
    band: np.ndarray       # 기준 범위 폭 = 섭취 전 1초 평균의 표준편차


# ───────────────────────── 1. 전처리 ─────────────────────────

def read_raw(folder, kind, columns):
    """rt_*_{kind}.csv 파일을 모두 읽어 하나의 표로 합친다."""
    files = sorted(folder.glob(f"rt_*_{kind}.csv"))
    if not files:
        raise FileNotFoundError(f"{folder}에 {kind} CSV가 없습니다.")

    rows = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    rows = rows.drop_duplicates()  # 모든 열이 똑같은 중복 행만 지운다.
    rows = rows[KEY + ["offset_min"] + columns]

    numbers = ["session", "offset_min"] + [c for c in columns if c != "result"]
    rows[numbers] = rows[numbers].apply(pd.to_numeric, errors="coerce")
    rows[numbers] = rows[numbers].replace([np.inf, -np.inf], np.nan)
    if rows[KEY + ["offset_min"]].isna().any().any():
        raise ValueError("실험 구분, 세션 번호 또는 offset_min을 확인하세요.")
    return rows.sort_values(KEY + ["offset_min"], ignore_index=True)


def frozen_seconds(device):
    """누적 박동 수(beats)가 같은 값으로 멈춰 있던 시간(초)을 행마다 구한다."""
    keys = device[KEY + ["beats"]]
    new_block = (keys != keys.shift()).any(axis=1)  # 세션이나 박동 수가 바뀌면 새 구간
    clock = device.groupby(new_block.cumsum()).offset_min
    return (clock.transform("max") - clock.transform("min")) * 60


def mark_device(device):
    """센서 행마다 제외 사유를 적고, 제외한 칸은 NaN으로 바꾼다. 행은 지우지 않는다."""
    out_of_range = (device[["rmssd", "sdnn", "beats"]] < 0).any(axis=1) | ~device.pnn50.between(0, 100)
    hrv_all_zero = (device[["rmssd", "sdnn", "pnn50"]] == 0).all(axis=1)

    # 여러 조건에 걸리면 앞에 있는 사유를 기록한다.
    rules = {
        "missing": device[SIGNALS + ["beats"]].isna().any(axis=1),
        "no_pulse": device.bpm == 0,
        "bpm_range": ~device.bpm.between(40, 180),
        "invalid_value": out_of_range,
        "hrv_all_zero": hrv_all_zero,
        "beats_frozen": frozen_seconds(device) >= 5,
    }
    device["reason"] = np.select(list(rules.values()), list(rules.keys()), default="")
    device.loc[device.reason != "", SIGNALS] = np.nan

    # 세션 안에서 유효한 심박수가 80% 이상이면 센서가 정상이라고 본다.
    bpm = device.groupby(KEY).bpm
    valid_ratio = bpm.transform("count") / bpm.transform("size")
    device["sensor_ok"] = (valid_ratio >= 0.8).astype(int)
    return device


def mark_reaction(reaction):
    """반응 시간은 result가 ok이고 양수인 값만 쓴다."""
    rules = {"not_ok": reaction.result != "ok", "invalid_rt": ~(reaction.rt_ms > 0)}
    reaction["reason"] = np.select(list(rules.values()), list(rules.keys()), default="")
    reaction.loc[reaction.reason != "", "rt_ms"] = np.nan
    return reaction


def summarize(device, reaction):
    """전처리 확인용 세션 표. 이상값의 영향을 줄이려고 중앙값을 쓴다."""
    groups = pd.concat([device, reaction]).groupby(KEY)
    table = groups.offset_min.agg(offset_min="min", end_min="max")
    table["device_n"] = groups.sensor_ok.count()
    table["valid_n"] = groups.bpm.count()
    table["valid_ratio"] = (table.valid_n / table.device_n).fillna(0).round(4)
    table["beat_resets"] = groups.beats.agg(lambda beats: (beats.diff() < 0).sum())
    table["sensor_ok"] = groups.sensor_ok.max().fillna(0).astype(int)
    table["reaction_n"] = groups.size() - table.device_n
    table["rt_valid_n"] = groups.rt_ms.count()
    table[FEATURES] = groups[FEATURES].median()
    table.loc[table.sensor_ok == 0, SIGNALS] = np.nan
    table = table.reset_index()

    # 같은 날 섭취 전 세션들의 평균을 빼서 변화량을 만든다.
    day = [table.run_id.str[:8], table.tag, table.intake_hhmm]
    before_intake = table[FEATURES].where(table.end_min < 0, axis=0)
    baseline = before_intake.groupby(day).transform("mean")
    table[["delta_" + k for k in FEATURES]] = (table[FEATURES] - baseline).round(4)
    return table.sort_values(["run_id", "offset_min"])


def preprocess(raw_folder, out_folder):
    device = read_raw(raw_folder, "device", SIGNALS + ["beats"])
    reaction = read_raw(raw_folder, "reaction", ["trial", "rt_ms", "result"])
    original = device.copy(), reaction.copy()  # 전처리 전후 그래프에 쓴다.

    device = mark_device(device)
    reaction = mark_reaction(reaction)
    sessions = summarize(device, reaction)

    out_folder.mkdir(parents=True, exist_ok=True)
    tables = {"device_clean": device, "reaction_clean": reaction, "sessions": sessions}
    for name, table in tables.items():
        table.to_csv(out_folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    return original, device, reaction


# ───────────────────────── 2. 실험 입력 만들기 ─────────────────────────

def per_second(part):
    """세션 안에서 1초 단위로 평균을 낸다. 측정하지 않은 초는 NaN으로 남긴다."""
    second = np.floor((part.offset_min * 60).round(6)).astype(int)
    means = part.groupby(second)[FEATURES].mean()
    return means.reindex(range(second.min(), second.max() + 1))


def make_day(name, control, rows):
    sessions, before_intake = [], []
    for _, part in rows.groupby(KEY):
        values = part[FEATURES].mean()                 # 실험 A: 세션 평균
        if not (part.sensor_ok == 1).any():            # 센서 불량 세션은 생체 신호만 비운다.
            values[SIGNALS] = np.nan
        seconds = per_second(part)                     # 실험 B: 1초 평균
        before_intake.append(seconds[seconds.index < 0])
        sessions.append(Session(time=part.offset_min.min(), values=values.to_numpy(),
                                seconds=seconds[SIGNALS].to_numpy()))

    sessions.sort(key=lambda s: s.time)
    baseline = rows.loc[rows.offset_min < 0, FEATURES].median()
    band = pd.concat(before_intake).std(ddof=0)
    return Day(name=name, control=control, sessions=sessions,
               baseline=baseline.to_numpy(), band=band.to_numpy())


def read_days(clean_folder):
    """날짜·섭취 시각·조건(일반/대조/합성)이 같은 기록을 하루로 묶는다."""
    files = [clean_folder / "device_clean.csv", clean_folder / "reaction_clean.csv"]
    rows = pd.concat([pd.read_csv(f, dtype={"intake_hhmm": str}) for f in files], ignore_index=True)
    date = rows.run_id.str[:8]
    condition = rows.tag.where(rows.tag.isin(["control", "synthetic"]), "day")

    days = []
    for (day_date, intake, kind), day_rows in rows.groupby([date, rows.intake_hhmm, condition]):
        name = "synthetic" if kind == "synthetic" else f"{day_date}_{intake}_{kind}"
        days.append(make_day(name, kind == "control", day_rows))
    return days


# ───────────────────────── 합성 데이터 ─────────────────────────

def generate_synthetic(folder, seed=42):
    """실제 데이터가 없을 때 코드 점검에만 쓰는 합성 예시. 실제 CSV와 열 구성이 같다."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    # 12세션 × 6분 × 초당 10행. 세션은 -20분부터 10분 간격으로 시작한다.
    index = np.arange(12 * 3600)
    session = index // 3600
    t = session * 10 - 20 + (index % 3600) / 600
    post = np.maximum(t, 0)
    effect = (1 - np.exp(-post / 12)) * np.exp(-post / 55)  # 올라갔다가 천천히 돌아오는 모양

    base = pd.DataFrame(dict(saved_at="2000-01-01T05:00:00Z", run_id="20000101_133753",
                             tag="synthetic", intake_hhmm=1400, session=session + 1))
    ms = np.rint((t + 20) * 60000).astype(int)
    timing = pd.DataFrame(dict(offset_min=t.round(8), rel_label=[f"{v:+.0f}m" for v in t]))

    values = [90, 40, 32, 15] + effect[:, None] * [12, -10, -6, -8]
    values += rng.normal(size=values.shape) * [2, 3, 2, 2]
    signals = pd.DataFrame(values.round(2), columns=SIGNALS)
    device = pd.concat([base.assign(pc_ms=ms), timing.assign(dev_ms=ms, phase=0), signals], axis=1)
    device["beats"] = (signals.bpm.cumsum() / 600).astype(int)

    # 반응 시간 검사는 세션마다 5초 간격으로 10회
    trials = np.arange(50, 501, 50) + np.arange(12)[:, None] * 3600
    rt = np.rint(220 - 15 * effect + rng.normal(0, 12, len(t)))
    timing = timing.assign(trial=(index % 3600) // 50, go_ms=ms, rt_ms=rt, result="ok", phase=0)
    reaction = pd.concat([base, timing, signals], axis=1).iloc[trials.flatten()]

    for kind, table in [("device", device), ("reaction", reaction)]:
        table.to_csv(folder / f"rt_20000101_133753_intake1400_synthetic_{kind}.csv", index=False)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="합성 예시 CSV 만들기")
    parser.add_argument("--synthetic", required=True, type=Path, help="저장할 폴더")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_synthetic(args.synthetic, args.seed)
