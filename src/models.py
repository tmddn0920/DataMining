"""같은 입력을 서로 다른 구조로 압축하고 복원하는 작은 모델들."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, length, channels, latent):
        super().__init__()
        self.shape = (length, channels)
        size = length * channels
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(size, 64), nn.ReLU(),
                                 nn.Linear(64, latent), nn.Linear(latent, 64),
                                 nn.ReLU(), nn.Linear(64, size))

    def forward(self, x):
        return self.net(x).reshape(-1, *self.shape)


class LSTM(nn.Module):
    def __init__(self, length, channels, latent):
        super().__init__()
        self.encoder = nn.LSTM(channels, 16, batch_first=True)
        self.compress = nn.Linear(16, latent)
        self.decoder = nn.LSTM(latent, 16, batch_first=True)
        self.output = nn.Linear(16, channels)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        # 마지막 상태를 작은 벡터로 압축한 뒤 전체 시간 구간을 복원한다.
        z = self.compress(hidden[-1]).unsqueeze(1).expand(-1, x.shape[1], -1)
        decoded, _ = self.decoder(z)
        return self.output(decoded)


class TemporalPool(nn.Module):
    """CUDA에서도 반복 재현 가능한 시간 구간 평균."""
    def forward(self, x):
        return torch.stack([part.mean(dim=-1) for part in torch.tensor_split(x, 8, dim=-1)], dim=-1)


class CNN(nn.Module):
    def __init__(self, length, channels, latent):
        super().__init__()
        self.length = length
        self.encoder = nn.Sequential(nn.Conv1d(channels, 16, 5, padding=2), nn.ReLU(),
                                     TemporalPool(), nn.Flatten(),
                                     nn.Linear(128, latent))
        self.expand = nn.Linear(latent, 128)
        indices = torch.arange(length) * 8 // length
        self.register_buffer('upsample', nn.functional.one_hot(indices, 8).float().T)
        self.decoder = nn.Sequential(nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(16, channels, 5, padding=2))

    def forward(self, x):
        z = self.encoder(x.transpose(1, 2))
        h = self.expand(z).reshape(-1, 16, 8)
        h = h @ self.upsample
        return self.decoder(h).transpose(1, 2)


MODELS = {'mlp': MLP, 'lstm': LSTM, 'cnn': CNN}
