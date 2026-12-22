"""python main.py 한 번으로 전처리와 날짜별 실험 A, B를 실행한다."""
import numpy as np
import pandas as pd

import cli
import exp_a
import exp_b
from data import FEATURES, FILTER_RULE


def main(mode="all"):
    """mode: "all"은 두 실험, "a"·"b"는 한 실험만 (exp_a.py, exp_b.py에서 호출)."""
    args = cli.read_options()

    # 1. CSV를 읽고 날짜별로 나눈다. 대조일은 실험 A 그래프에 겹쳐 그리기만 한다.
    rebuild = args.preprocess or (mode == "all" and not args.rnn)
    root, days = cli.load_days(args.data, rebuild)
    if args.preprocess:
        return
    controls = [d for d in days if d.control]
    days = [d for d in days if not d.control]
    if not days or (args.day is not None and not 1 <= args.day <= len(days)):
        raise ValueError(f"현재 선택할 수 있는 섭취일은 {len(days)}개입니다.")

    # 2. 하루씩 따로 학습한다.
    reports = cli.load_reports(root, mode, args)
    for number, day in enumerate(days, start=1):
        if args.day is not None and number != args.day:
            continue
        print(f"\n{number}일차  {day.name}")
        if args.rnn:
            quick_rnn(day, args)
            continue

        out = root / "figures" / f"day{number}"
        out.mkdir(parents=True, exist_ok=True)
        report = reports.setdefault(f"day{number}", {})
        report.update(date=day.name.split("_")[0], sessions=len(day.sessions),
                      filter_rule=FILTER_RULE, backend="PyTorch")

        if mode in ("all", "a"):
            report["exp_a"] = exp_a.run(day, out, args, controls)
        if mode in ("all", "b"):
            tasks = ["next", "lag"] if mode == "all" else [args.task]
            for task in tasks:
                print("  기울기 비교", task)
                report["exp_b_" + task] = exp_b.run(day, out, task, args.k, args.epochs or 12,
                                                   args.seeds, args.max_min, args.hidden)

    # 3. 날짜별 요약표(summary.csv)와 상세 결과(results.json)를 저장한다.
    if not args.rnn:
        cli.save_reports(root, reports)
        print("결과 저장 완료", root / "figures")


def quick_rnn(day, args):
    """RNN만 빠르게 돌려 콘솔에 보여 준다. 결과 파일은 건드리지 않는다."""
    times, delta, split = exp_a.prepare(day, args.val, args.horizon)
    actual = delta[split:]
    scale = exp_a.fit_scaler(delta[:split]).scale_  # 지표마다 단위가 달라서 표준편차로 나눈다.

    rates = [0, args.dropout] if args.compare_dropout else [args.dropout]
    seeds = range(args.seeds) if args.compare_dropout else [args.seed]
    for rate in rates:
        scores = []
        for seed in seeds:
            pred, start, end = exp_a.predict(times, delta, split, "rnn", args.epochs or 100,
                                             args.hidden, seed, rate)
            estimate = pred[split:len(delta)]
            scores.append(np.nanmean(((estimate - actual) / scale) ** 2))
        print(f"드롭아웃 {rate:.0%}  검증 MSE {np.mean(scores):.4f}  (초기화 {len(scores)}회)")

    if not args.compare_dropout:
        print(f"학습 MSE {start:.4f} → {end:.5g}")
        # 검증 세션의 예측과 실측을 지표별로 나란히 보여 준다.
        index = times[split:len(delta)].round(2)
        table = pd.concat({"예측": pd.DataFrame(estimate, columns=FEATURES, index=index),
                           "실측": pd.DataFrame(actual, columns=FEATURES, index=index)}, axis=1)
        print(table.round(2).to_string(na_rep="결측"))


if __name__ == "__main__":
    main()
