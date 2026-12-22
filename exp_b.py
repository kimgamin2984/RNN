"""실험 B. 세션 안의 1초 평균 신호로 RNN과 LSTM의 기울기 소실을 비교한다.

과제 next : 다음 1초의 신호를 예측한다.
과제 lag  : k초 전의 신호를 복원한다 (오래 기억해야 풀 수 있다).
마지막 시점의 오차를 과거 입력으로 미분해서, 과거로 갈수록 기울기가 얼마나 작아지는지 본다.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence

from model import Model, masked_mse, train_model
from plots import plot_gradients


def make_batch(series, split, task, k):
    """세션별 1초 신호를 입력·정답 텐서 묶음으로 만든다.

    series: 세션마다 (초 수 × 신호 4개) 배열. 앞의 split개가 학습용이다.
    """
    # 표준화 기준은 학습용 세션에서만 구한다.
    train = np.vstack(series[:split])
    scaler = StandardScaler().fit(train[np.isfinite(train).all(axis=1)])

    # 정답: next는 1초 뒤 값(shift -1), lag는 k초 전 값(shift k). 세션 경계는 넘지 않는다.
    shift = -1 if task == "next" else k
    inputs, targets = [], []
    for values in series:
        z = scaler.transform(values)
        missing = np.isnan(z).any(axis=1)
        z[missing] = np.nan                       # 한 신호라도 비면 그 초 전체를 결측으로 본다.
        inputs.append(torch.tensor(np.column_stack([np.nan_to_num(z), missing])))
        targets.append(torch.tensor(pd.DataFrame(z).shift(shift).to_numpy()))

    # 길이가 다른 세션들을 한 묶음으로 만든다. 빈 정답(NaN)은 손실에서 빠진다.
    x = pad_sequence(inputs, batch_first=True)
    y = pad_sequence(targets, batch_first=True, padding_value=torch.nan)

    valid = torch.isfinite(y).all(dim=2).numpy()
    if not valid[:split].any():
        raise ValueError("학습 정답이 없습니다. 세션 길이와 k를 확인하세요.")
    last = np.where(valid, np.arange(y.size(1)), -1).max(axis=1)  # 세션별 마지막 유효 정답 위치
    return x, y, last, valid.sum(axis=1)


def input_gradients(model, x, y, last):
    """마지막 유효 시점의 오차 L_last를 각 시점의 입력 x_t로 미분한 크기 ‖∂L/∂x_t‖₂.

    돌려주는 표의 열 번호 = 마지막 시점에서 과거로 거슬러 간 거리(초)
    """
    model.eval()
    x = x.clone().requires_grad_()
    pred = model(x)

    sessions = np.flatnonzero(last >= 0)
    error = pred[sessions, last[sessions]] - y[sessions, last[sessions]]
    loss = error.square().mean(dim=1).sum()            # 세션마다 마지막 시점의 MSE를 더한다.
    grad = torch.autograd.grad(loss, x)[0]
    norm = np.hypot.reduce(grad.numpy(), axis=2)       # 아주 작은 수도 안정적으로 계산한다.

    by_distance = np.full((len(last), last.max() + 1), np.nan)
    for i in sessions:
        length = last[i] + 1
        by_distance[i, :length] = norm[i, :length][::-1]   # 거꾸로: 0초 전, 1초 전, 2초 전, …
    return pred.detach(), by_distance


def train_and_measure(kind, x, y, last, split, epochs, hidden, seed):
    """초기화 하나에 대해 학습 전·후의 예측값과 입력 기울기를 잰다."""
    model = Model(kind, n_inputs=5, n_outputs=4, hidden=hidden, seed=seed)
    results = {}
    for stage in ["before", "after"]:
        if stage == "after":
            train_model(model, x[:split], y[:split], epochs)
        pred, grads = input_gradients(model, x, y, last)
        results[stage] = dict(grads=grads, pred=pred)
    n_parameters = sum(p.numel() for p in model.parameters())
    return results, n_parameters


def save_tables(out, stem, last, curves):
    # 거리별 평균 기울기와 그 거리까지 남아 있는 세션 수
    means = pd.DataFrame({name: np.nanmean(c, axis=0) for name, c in curves.items()})
    sessions_left = [(last >= d).sum() for d in means.index]
    means.assign(sessions=sessions_left).to_csv(out / f"{stem}_gradients.csv", index_label="distance_s")

    # 세션별 상세 값
    rows = []
    for i, end in enumerate(last):
        for d in range(end + 1):
            rows.append([i + 1, end - d, d, *[c[i, d] for c in curves.values()]])
    columns = ["session_order", "input_index", "distance_s", *curves]
    pd.DataFrame(rows, columns=columns).to_csv(out / f"{stem}_sessions.csv", index=False)
    return means


def run(day, out, task="next", k=60, epochs=12, seeds=5, max_min=96.0, hidden=6):
    series = [s.seconds for s in day.sessions if s.time <= max_min]
    if not series or task not in ("next", "lag") or min(k, epochs, seeds, hidden) < 1:
        raise ValueError("실험 B의 세션과 실행 옵션을 확인하세요.")
    split = max(1, int(len(series) * 0.8))  # 시간순 앞 80% 학습, 나머지 검증
    x, y, last, counts = make_batch(series, split, task, k)

    result = dict(day=day.name, task=task, k=k if task == "lag" else None,
                  seeds=seeds, hidden=hidden, epochs=epochs, max_min=max_min, backend="torch",
                  sessions=len(series), train_sessions=split, lengths_s=[len(s) for s in series],
                  valid_targets=counts.tolist(), last_output_index=last.tolist())

    curves = {}
    for name in ["RNN", "LSTM"]:
        runs = []
        for seed in range(seeds):
            measured, n_parameters = train_and_measure(name.lower(), x, y, last, split,
                                                       epochs, hidden, seed)
            runs.append(measured)

        # 초기화 여러 번의 평균을 낸다. 검증 세션에 정답이 없으면 검증 MSE는 기록하지 않는다.
        stats = {}
        for stage in ["before", "after"]:
            curves[f"{name}_{stage}"] = np.mean([r[stage]["grads"] for r in runs], axis=0)
            for part, rows in [("train", slice(None, split)), ("val", slice(split, None))]:
                if counts[rows].sum():
                    scores = [masked_mse(r[stage]["pred"][rows], y[rows]).item() for r in runs]
                    stats[f"{part}_mse_{stage}"] = np.mean(scores)
        stats["parameters"] = n_parameters
        result[name] = stats

    stem = f"exp_b_{task}"
    means = save_tables(out, stem, last, curves)
    title = "다음 1초 예측" if task == "next" else f"{k}초 전 신호 복원"
    plot_gradients(out / f"{stem}.png", f"{day.name}  |  {title}", means, last, task, k, seeds)

    distances = sorted({0, 10, 60, 120, 300, k, int(last.max())})
    result["gradient_by_distance_s"] = {str(d): means.loc[d].to_dict()
                                        for d in distances if d in means.index}
    return result


if __name__ == "__main__":
    from main import main
    main("b")
