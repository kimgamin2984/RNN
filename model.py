"""RNN·LSTM 신경망과 학습 함수.

신경망 계산, 역전파(BPTT), 가중치 갱신은 모두 PyTorch가 맡는다.
실험 A와 B는 이 파일의 Model, masked_mse, train_model만 가져다 쓴다.
"""
import torch
from torch import nn

torch.set_num_threads(1)  # 수열이 짧아서 CPU 한 스레드로 충분하다.

LAYERS = {"rnn": nn.RNN, "lstm": nn.LSTM}


class Model(nn.Module):
    """수열을 시간 순서대로 읽고(RNN 또는 LSTM), 시점마다 예측값을 낸다(Linear)."""

    def __init__(self, kind, n_inputs, n_outputs, hidden=6, dropout=0.0, seed=0):
        super().__init__()
        torch.manual_seed(seed)  # seed가 같으면 초기 가중치도 같다.
        self.memory = LAYERS[kind](n_inputs, hidden, batch_first=True)
        self.dropout = nn.Dropout1d(dropout)
        self.output = nn.Linear(hidden, n_outputs)
        self.double()  # 아주 작은 기울기까지 비교하려고 64비트 실수를 쓴다.

    def forward(self, x):
        # x의 모양: (수열 수, 시간, 입력 변수 수)
        hidden_states, _ = self.memory(x)
        # Dropout1d는 (수열, 뉴런, 시간) 순서를 받는다.
        # 그래서 한 수열 안에서는 모든 시점에 같은 뉴런이 꺼진다.
        hidden_states = self.dropout(hidden_states.transpose(1, 2)).transpose(1, 2)
        return self.output(hidden_states)


def masked_mse(prediction, target):
    """정답이 있는 칸(NaN이 아닌 칸)만 골라 평균제곱오차를 계산한다."""
    valid = torch.isfinite(target)
    return nn.functional.mse_loss(prediction[valid], target[valid])


def train_model(model, x, y, epochs):
    """Adam으로 epochs번 학습하고, 드롭아웃을 끈 평가 모드로 돌려준다."""
    if not torch.isfinite(y).any():
        raise ValueError("학습할 정답이 없습니다. 세션 길이와 결측값을 확인하세요.")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = masked_mse(model(x), y)
        loss.backward()                                      # 시간 역전파
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # 기울기 폭주 방지
        optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate_loss(model, x, y):
    """학습하지 않고 현재 모델의 손실만 계산한다."""
    model.eval()
    return masked_mse(model(x), y).item()
