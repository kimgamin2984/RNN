# 생체 신호 예측과 RNN·LSTM 기울기 비교

## 실행하기

프로젝트 폴더에서 PowerShell을 열고 한 줄만 실행하면 된다.

```powershell
.\.venv\Scripts\python.exe main.py
```

원본 CSV를 전처리한 뒤 날짜별로 실험 A와 B를 진행한다. 결과를 한눈에 보려면 `figures/summary.csv`를 연다. 같은 실험을 다시 실행하면 해당 결과가 갱신된다.

새 컴퓨터에서는 Python 3.12로 `python -m venv .venv`를 실행한 다음 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`로 설치한다. 아래 예시는 가상 환경을 켜 두었을 때의 명령이다. 가상 환경을 켜지 않았다면 `python` 자리에 `.\.venv\Scripts\python.exe`를 쓴다.

| 원하는 작업 | 명령 |
| --- | --- |
| 전처리와 전후 그래프만 생성 | `python main.py --preprocess` |
| 이미 전처리한 파일로 두 실험 실행 | `python main.py --data processed` |
| 1일차 RNN만 빠르게 학습하고 화면에 출력 | `python main.py --rnn --day 1` |
| 1일차 RNN 드롭아웃 0%와 20% 비교 | `python main.py --compare-dropout --day 1` |
| 실험 A만 실행 | `python exp_a.py --model both` |
| 실험 B에서 다음 1초 예측 | `python exp_b.py --task next` |
| 실험 B에서 60초 전 신호 복원 | `python exp_b.py --task lag --k 60 --max-min 96` |

어느 실험이든 `--day 2`처럼 날짜 순번을 지정할 수 있다. 실험 A에서는 `--model rnn` 또는 `--model lstm`으로 한 종류만 실행할 수 있다. 원본이 없으면 별도 폴더에서 합성 예시를 쓴다. 직접 합성 자료를 만들어 보려면 `python data.py --synthetic demo` 다음에 `python main.py --data demo`를 실행한다. 결과는 `demo/`에 저장된다.

## 코드 읽는 순서

1. **model.py**에서 신경망 하나를 이해한다. `nn.RNN` 또는 `nn.LSTM`이 시간 순서대로 신호를 읽으면 `nn.Linear`가 예측값으로 바꾼다. `train_model`에서 `loss.backward()`가 기울기를 계산하고 `optimizer.step()`이 가중치를 고친다.
2. **data.py**에서 `preprocess`가 이상치를 표시하고 `read_days`가 날짜별 `Day`(세션 목록·기준값·기준 범위)를 만든다.
3. **exp_a.py**의 `predict`는 다음 세션을 예측한다. **exp_b.py**의 `input_gradients`는 마지막 오차가 과거 입력에 얼마나 민감한지 계산한다.
4. **main.py**에서 전처리, 날짜별 실험, 저장 순서를 읽는다. 명령줄 옵션과 파일 입출력은 **cli.py**, 모든 그래프는 **plots.py**에 있다.

| 작업 | 사용하는 라이브러리 함수 |
| --- | --- |
| 세션별 통계와 결측값 처리 | pandas `groupby`, `median`, `ffill` |
| 학습 구간의 평균과 표준편차로 표준화 | scikit-learn `StandardScaler` |
| 지수 감쇠식의 크기와 예측 오차 계산 | NumPy `dot`, scikit-learn `mean_squared_error` |
| 다음 초 또는 k초 전 정답 만들기 | pandas `shift(-1)`, `shift(k)` |
| 길이가 다른 세션을 묶기 | PyTorch `pad_sequence` |
| 마지막 오차의 입력 기울기 계산 | PyTorch `autograd.grad` |
| NumPy 예측값과 결측치를 JSON에 저장 | orjson `dumps` |

## 데이터가 모델로 들어가는 과정

- `data/`의 장치·반응 CSV에서 시간은 `offset_min`만 쓴다. 날짜와 섭취 시각이 같은 추가 기록도 함께 읽는다. 대조일은 `tag=control`로 표시하면 실험 A 그래프에 따로 표시된다.
- 40~180 bpm을 벗어나는 값, HRV 세 지표가 모두 0인 값, 누적 박동 수가 5초 이상 멈춘 구간 등을 결측 처리한다. 반응 시간은 `result=ok`이고 양수인 경우에 사용한다. 제외 사유는 `reason`에 남는다.
- 모델은 `processed/device_clean.csv`와 `processed/reaction_clean.csv`에서 세션 평균과 1초 평균을 계산한다. `processed/sessions.csv`는 전처리 확인용 중앙값 표다. 전후 그래프는 `processed/run*_comparison.png`에서 확인한다.

## 결과 읽기

**실험 A**는 날짜별 섭취 전 중앙값을 빼서 변화량을 만든다. 센서 유효율이 80% 미만인 세션에서도 유효한 반응 시간은 유지한다. 경과 시간, 전 세션과의 간격, 지표 5개의 변화량, 결측 표시를 입력한다. 마지막 3세션을 검증에 남기고 학습 자료로만 표준화한다. 검증 중에는 직전까지의 실측을 쓴다. 이후에는 예측값을 다음 입력으로 사용한다. 96분 이후의 추가 실측은 외삽과 비교할 때만 쓴다.

- `figures/day1/exp_a_curves.png`에서 실측, 직전값, 지수 감쇠, RNN, LSTM을 비교한다. `exp_a_decay.png`는 변화량의 절댓값, `exp_a_ablation.png`는 경과 시간 입력의 유무를 비교한다.
- `results.json`의 지표별 `onset_min`과 `end_min`은 섭취 전 1초 평균의 표준편차를 기준으로 정한다. 기준 범위 밖에서 2회 연속이면 시작, 이후 안에서 2회 연속이면 복귀로 보고 첫 시각을 기록한다. 간격이 15분을 넘으면 연속으로 세지 않는다. `null`은 판정할 수 없다는 뜻이다. `extrapolated`는 실측이 끝난 뒤의 추정이다.

**실험 B**는 세션을 시간순으로 나눠 앞 80%로 학습하고 나머지로 검증한다. 각 세션의 마지막 유효 예측 오차를 입력에 대해 미분한다. `exp_b_next.png`와 `exp_b_lag.png`에서 과거로 갈수록 기울기가 얼마나 작아지는지 로그 축으로 읽는다. 그래프는 초기화 5회 평균이며 거리별 숫자는 `*_gradients.csv`에 있다.

기본 실험은 CPU에서 은닉 뉴런 6개, 드롭아웃 0%, 실험 A 100회, 실험 B 12회로 학습한다. 빠른 RNN 실행은 출력층 앞에 드롭아웃 20%를 적용하며 `--dropout 0`으로 끌 수 있다. 검증 MSE는 표준화한 값으로 계산한다. 3일차에는 학습에 쓸 수 있는 섭취 후 생체 신호가 한 세션뿐이다. 이 점을 지나는 곡선이 여러 개이므로 지수 감쇠 모델이 고른 시간은 실제 감쇠 속도로 해석할 수 없다. 한 사람의 소수 세션에서 찾은 기준 범위 이탈과 복귀만으로 카페인 효과의 시작이나 종료를 확정할 수 없다.
