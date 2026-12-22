"""명령줄 옵션 읽기, 데이터 불러오기, 결과 파일 저장."""
import argparse
from pathlib import Path

import orjson
import pandas as pd

from data import generate_synthetic, preprocess, read_days
from plots import plot_raw


# ───────────────────────── 옵션 ─────────────────────────

def read_options():
    p = argparse.ArgumentParser(description="생체 신호 예측과 RNN·LSTM 기울기 비교")
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--day", type=int, help="한 날짜만 실행 (1부터 시작)")
    p.add_argument("--preprocess", action="store_true", help="전처리만 실행")

    quick = p.add_argument_group("빠른 RNN 실행 (결과 파일을 덮어쓰지 않음)")
    quick.add_argument("--rnn", action="store_true", help="RNN만 학습하고 콘솔에 출력")
    quick.add_argument("--compare-dropout", action="store_true", help="드롭아웃 0%%와 비교")
    quick.add_argument("--dropout", type=float, help="기본 0.2")

    model = p.add_argument_group("모델과 학습")
    model.add_argument("--model", choices=["rnn", "lstm", "both"], default="both")
    model.add_argument("--epochs", type=int, help="기본값은 실험 A 100회, B 12회")
    model.add_argument("--hidden", type=int, default=6, help="은닉 뉴런 수")
    model.add_argument("--seed", type=int, default=0)

    a = p.add_argument_group("실험 A")
    a.add_argument("--val", type=int, default=3, help="검증 세션 수")
    a.add_argument("--horizon", type=int, default=360, help="외삽할 마지막 시각 (분)")

    b = p.add_argument_group("실험 B")
    b.add_argument("--task", choices=["next", "lag"], default="next")
    b.add_argument("--k", type=int, default=60, help="lag 과제에서 복원할 과거 거리 (초)")
    b.add_argument("--seeds", type=int, default=5, help="평균 낼 초기화 횟수")
    b.add_argument("--max-min", type=float, default=96, help="이 시각까지의 세션만 사용 (분)")

    args = p.parse_args()
    if args.compare_dropout:
        args.rnn = True
    if args.dropout is not None and not args.rnn:
        p.error("--dropout은 --rnn 또는 --compare-dropout과 함께 쓰세요.")
    if args.dropout is None:
        args.dropout = 0.2
    if not 0 <= args.dropout < 1 or (args.compare_dropout and args.dropout == 0):
        p.error("드롭아웃은 0 이상 1 미만으로, 비교할 때는 0보다 크게 설정하세요.")
    if min(args.k, args.seeds, args.hidden, args.val) < 1:
        p.error("k, 검증 세션 수, 반복 횟수, 뉴런 수는 양수여야 합니다.")
    if args.horizon < 110 or (args.epochs is not None and args.epochs < 1):
        p.error("horizon은 110분 이상, epochs는 1 이상이어야 합니다.")
    return args


# ───────────────────────── 데이터 불러오기 ─────────────────────────

def load_days(folder, rebuild):
    """원본 폴더(data) 또는 전처리 폴더(processed)를 받아 날짜별 자료를 돌려준다.

    돌려주는 값: (결과를 저장할 프로젝트 폴더, Day 목록)
    """
    folder = folder.resolve()
    root = folder.parent if folder.name in ("data", "processed") else folder
    clean = root / "processed"
    raw_files = list(folder.glob("rt_*.csv"))

    # 전처리본을 직접 지정했거나, 원본 없이 전처리본만 있으면 그대로 읽는다.
    if folder == clean or (not raw_files and (clean / "device_clean.csv").exists()):
        return root, read_days(clean)

    if not raw_files:
        print("측정 파일이 없어 demo 폴더에 합성 데이터를 만듭니다.")
        root = folder = root / "demo"
        clean = root / "processed"
        generate_synthetic(folder)
        rebuild = True

    # 원본이 전처리본보다 새로우면 다시 전처리한다.
    newest_raw = max(p.stat().st_mtime_ns for p in raw_files)
    saved = [clean / "device_clean.csv", clean / "reaction_clean.csv"]
    outdated = any(not p.exists() or p.stat().st_mtime_ns < newest_raw for p in saved)
    if rebuild or outdated:
        original, device, reaction = preprocess(folder, clean)
        plot_raw(original, device, reaction, clean)
        print(f"전처리 완료  센서 {len(device):,}행, 반응 {len(reaction):,}행")
    return root, read_days(clean)


# ───────────────────────── 결과 저장 ─────────────────────────

def load_reports(root, mode, args):
    """일부 실험이나 한 날짜만 실행할 때는 기존 결과에 덮어쓰도록 불러온다."""
    path = root / "results.json"
    if path.exists() and not args.rnn and (mode != "all" or args.day):
        return orjson.loads(path.read_bytes())
    return {}


def summary_row(day, report):
    """summary.csv의 한 줄: 날짜별 핵심 숫자만 모은다."""
    row = {"day": day, "date": report["date"], "sessions_total": report["sessions"]}

    if "exp_a" in report:
        models = report["exp_a"]["models"]
        counts = models["last"]["counts"]
        row["exp_a_val_sensor_n_per_metric"] = counts["bpm"]
        row["exp_a_val_rt_n"] = counts["rt_ms"]
        for name, model in models.items():
            row[name + "_mse"] = model["mse"]

    for task in ["next", "lag"]:
        b = report.get("exp_b_" + task)
        if b is None:
            continue
        row["exp_b_sessions"] = b["sessions"]
        prefix = "next" if task == "next" else f"lag{b['k']}"
        for model in ["RNN", "LSTM"]:
            key = f"{prefix}_{model.lower()}"
            row[key + "_mse"] = b[model].get("val_mse_after")
            if task == "lag":
                grad = b["gradient_by_distance_s"].get(str(b["k"]), {})
                row[f"{key}_grad_{b['k']}s"] = grad.get(model + "_after")

    row["report"] = "../results.json"
    return row


def save_reports(root, reports):
    table = pd.DataFrame([summary_row(day, report) for day, report in reports.items()])
    table.to_csv(root / "figures/summary.csv", index=False, encoding="utf-8-sig")
    options = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_INDENT_2
    (root / "results.json").write_bytes(orjson.dumps(reports, option=options))
