"""실험 A. 세션 하나를 한 시점으로 보고, 다음 세션의 변화량을 예측한다.

흐름: prepare → predict(RNN·LSTM) + baselines(비교 모델) → evaluate → 그래프·표 저장
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from data import FEATURES
from model import Model, evaluate_loss, train_model
from plots import plot_curves

LAST_MEASURED_MIN = 96   # 이 시각까지의 세션으로 학습·검증하고, 이후는 외삽과 비교만 한다.


def prepare(day, val=3, horizon=360):
    """측정 시각, 섭취 전 대비 변화량, 검증 시작 위치를 만든다.

    돌려주는 times = 실측 세션 시각 + 실측이 끝난 뒤 10분 간격 예측 시각
    """
    sessions = [s for s in day.sessions if s.time <= LAST_MEASURED_MIN]
    measured = np.array([s.time for s in sessions])
    delta = np.array([s.values for s in sessions]) - day.baseline
    split = len(measured) - val  # 이 위치부터 검증 구간
    if split < 3 or val < 1 or measured[0] >= 0 or measured[split - 1] < 0:
        raise ValueError("섭취 전 기록과 학습·검증용 세션 수를 확인하세요.")

    # 저녁 추가 측정이 있으면, 측정마다 서로 다른 예측 시각을 배정할 만큼 길게 예측한다.
    late = [s.time for s in day.sessions if s.time > LAST_MEASURED_MIN]
    if late:
        horizon = max(horizon, max(late), round(late[0] / 10) * 10 + 10 * (len(late) - 1))
    # 예: 마지막 세션이 +90분이면 +100분부터 10분 간격
    future = np.arange(round(measured[-1] / 10) * 10 + 10, horizon + 6, 10)
    return np.r_[measured, future], delta, split


def fit_scaler(train):
    """학습 구간으로 StandardScaler를 맞춘다. 통째로 빈 지표는 0으로 채워 오류를 막는다."""
    data = train.copy()
    data[:, np.isnan(data).all(axis=0)] = 0
    return StandardScaler().fit(data)


def as_batch(array):
    """(시간, 변수) 배열을 수열 하나짜리 묶음 (1, 시간, 변수) 텐서로 바꾼다."""
    return torch.tensor(np.asarray(array)).unsqueeze(0)


def predict(times, delta, split, kind, epochs=100, hidden=6, seed=0, dropout=0.0, use_time=True):
    """모델을 학습하고 모든 예측 시각의 변화량을 돌려준다.

    돌려주는 값: (예측 표, 학습 전 손실, 학습 후 손실)
    """
    n = len(delta)
    t = times[:n]

    # 1) 입력 8개: 경과 시간, 직전 세션과의 간격, 변화량 5개, 결측 표시
    gap = np.diff(t, prepend=t[0])
    missing = np.isnan(delta).any(axis=1)
    inputs = np.column_stack([t, gap, delta, missing])

    # 2) 입력 i번째의 정답은 i+1번째 세션이다. 표준화 기준은 학습 구간에서만 구한다.
    x_scaler = fit_scaler(inputs[:split - 1])
    y_scaler = fit_scaler(delta[:split])
    if not use_time:
        inputs[:, 0] = x_scaler.mean_[0]  # 표준화하면 경과 시간이 모두 0이 된다.
    x = as_batch(np.nan_to_num(x_scaler.transform(inputs)))
    target = y_scaler.transform(delta[1:split])
    target[t[1:split] < 0] = np.nan       # 섭취 전 세션은 은닉 상태만 준비하고 정답으로 쓰지 않는다.
    y = as_batch(target)

    # 3) 학습
    model = Model(kind, n_inputs=8, n_outputs=5, hidden=hidden, dropout=dropout, seed=seed)
    train_x = x[:, :split - 1]
    initial_loss = evaluate_loss(model, train_x, y)
    train_model(model, train_x, y, epochs)
    final_loss = evaluate_loss(model, train_x, y)

    pred = np.full((len(times), 5), np.nan)
    with torch.no_grad():
        # 4) 실측이 있는 동안: 직전 세션의 실측을 넣고 다음 세션을 예측한다.
        pred[1:n + 1] = y_scaler.inverse_transform(model(x)[0].numpy())

        # 5) 실측이 끝난 뒤: 방금 예측한 값을 다음 입력으로 다시 넣는다.
        for i in range(n, len(times) - 1):
            elapsed = times[i] if use_time else x_scaler.mean_[0]
            row = [elapsed, times[i] - times[i - 1], *pred[i], 0]
            x = torch.cat([x, as_batch(x_scaler.transform([row]))], dim=1)
            pred[i + 1] = y_scaler.inverse_transform(model(x)[:, -1].numpy())[0]
    return pred, initial_loss, final_loss


# ───────────────────────── 비교 모델 ─────────────────────────

def exp_decay(times, y, valid):
    """y = A × exp(-t/τ). 감쇠 시간 τ 후보 100개 중 오차가 가장 작은 곡선을 고른다."""
    best_error, best_curve = np.inf, None
    for tau in np.geomspace(2, 600, 100):
        curve = np.exp(-times / tau)
        x = curve[:len(y)][valid]
        # 원점을 지나는 직선 y = A × x 의 최소제곱 기울기가 곡선의 크기 A다.
        amplitude = np.dot(x, y[valid]) / np.dot(x, x)
        error = mean_squared_error(y[valid], amplitude * x)
        if error < best_error:
            best_error, best_curve = error, amplitude * curve
    return best_curve


def baselines(times, delta, split):
    # 직전값 모델: 마지막으로 측정된 값이 그대로 유지된다고 본다.
    last = pd.DataFrame(delta).reindex(range(len(times))).ffill().shift().to_numpy(copy=True)

    decay = np.full_like(last, np.nan)
    for j, y in enumerate(delta[:split].T):
        valid = (times[:split] >= 0) & np.isfinite(y)
        if valid.any():
            decay[:, j] = exp_decay(times, y, valid)
    return {"last": last, "exp_decay": decay}


# ───────────────────────── 평가 ─────────────────────────

def segment(i, split, n):
    """i번째와 i+1번째 시점이 어느 구간(학습·검증·외삽)에 걸쳐 있는지."""
    if i + 1 >= n:
        return "extrapolated"
    if i < split <= i + 1:
        return "fit_and_validation"
    return "fitted" if i + 1 < split else "validation_prediction"


def find_events(times, values, band, split, n, observed=False):
    """지표마다 효과의 시작과 종료 시각을 찾는다.

    시작: 기준 범위 밖이 2회 연속인 첫 시각
    종료: 시작 이후 기준 범위 안이 2회 연속인 첫 시각
    섭취 전이거나 두 시각이 15분 넘게 떨어져 있으면 연속으로 세지 않는다.
    """
    result = {}
    for name, column, width in zip(FEATURES, values.T, band):
        row = {"onset_min": None, "end_min": None,
               "onset_status": "not_detected", "end_status": "not_detected"}
        for i in range(len(column) - 1):
            if times[i] < 0 or times[i + 1] - times[i] > 15 or not width > 0:
                continue
            pair = np.abs(column[i:i + 2])
            if row["onset_min"] is None and (pair > width).all():
                key = "onset"
            elif row["onset_min"] is not None and (pair <= width).all():
                key = "end"
            else:
                continue
            row[key + "_min"] = float(times[i])
            row[key + "_status"] = "observed" if observed else segment(i, split, n)
            if key == "end":
                break
        result[name] = row
    return result


def compare_late(times, pred, n, late):
    """저녁 추가 측정마다 가장 가까운 예측 시각을 하나씩(중복 없이) 짝지어 비교한다."""
    available = list(range(n, len(times)))
    checks = []
    for s in late:
        i = min(available, key=lambda j: abs(times[j] - s["time"]))
        available.remove(i)
        checks.append(dict(time=s["time"], forecast_min=times[i], gap_min=abs(times[i] - s["time"]),
                           predicted=dict(zip(FEATURES, pred[i])),
                           error=dict(zip(FEATURES, pred[i] - s["delta"]))))
    return checks


def evaluate(times, delta, split, pred, band, late):
    n = len(delta)
    error = pred[split:n] - delta[split:]
    valid = np.isfinite(error)
    # 지표마다 단위가 다르므로 학습 구간의 표준편차로 나눠서 MSE를 낸다.
    scale = fit_scaler(delta[:split]).scale_
    score = np.mean((error / scale)[valid] ** 2) if valid.any() else np.nan
    return dict(mse=score,
                mse_by_feature=pd.DataFrame(error ** 2, columns=FEATURES).mean().to_dict(),
                n_valid=int(valid.sum()),
                counts=dict(zip(FEATURES, valid.sum(axis=0).tolist())),
                events=find_events(times, pred, band, split, n),
                late_check=compare_late(times, pred, n, late))


def save_curves_table(out, times, delta, split, curves):
    """그래프에 그린 모든 곡선을 CSV 한 장에 모은다."""
    n = len(delta)
    tables = []
    for name, values in {"actual": delta, **curves}.items():
        table = pd.DataFrame(values, columns=FEATURES)
        table[["abs_" + k for k in FEATURES]] = table[FEATURES].abs()
        table["model"] = name
        table["offset_min"] = times[:len(table)]
        table["segment"] = np.where(table.index < split, "train",
                                    np.where(table.index < n, "validation", "extrapolated"))
        tables.append(table)
    pd.concat(tables).to_csv(out / "exp_a_curves.csv", index=False, encoding="utf-8-sig")


def run(day, out, args, controls):
    epochs = args.epochs or 100
    times, delta, split = prepare(day, args.val, args.horizon)
    n = len(delta)

    # 비교 모델 2개 + (RNN, LSTM) × (경과 시간 입력 있음, 없음)
    curves = baselines(times, delta, split)
    kinds = ["rnn", "lstm"] if args.model == "both" else [args.model]
    for kind in kinds:
        curves[kind], _, _ = predict(times, delta, split, kind, epochs, args.hidden, args.seed)
        curves[kind + "_no_time"], _, _ = predict(times, delta, split, kind, epochs, args.hidden,
                                                  args.seed, use_time=False)

    late = [dict(time=s.time, delta=s.values - day.baseline)
            for s in day.sessions if s.time > LAST_MEASURED_MIN]
    results = {}
    for name, pred in curves.items():
        pred[times < 0] = np.nan
        results[name] = evaluate(times, delta, split, pred, day.band, late)
        print(f"  {name:14} 검증 MSE {results[name]['mse']:.4f}")

    save_curves_table(out, times, delta, split, curves)
    plot_curves(out, day.name, times, delta, split, curves, day.band, late, controls)

    observed_times = [s.time for s in day.sessions]
    observed_delta = np.array([s.values for s in day.sessions]) - day.baseline
    return dict(day=day.name, baseline=dict(zip(FEATURES, day.baseline)),
                band=dict(zip(FEATURES, day.band)),
                epochs=epochs, hidden=args.hidden, seed=args.seed,
                train_min=times[:split].tolist(), validation_min=times[split:n].tolist(),
                forecast_grid_min=times[n:].tolist(), late_measurements=late, models=results,
                observed=find_events(observed_times, observed_delta, day.band, split, n,
                                     observed=True))


if __name__ == "__main__":
    from main import main
    main("a")
