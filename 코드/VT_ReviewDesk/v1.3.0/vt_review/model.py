"""독립 1.2 B0 CNN: 경보 전 파형의 가용성 마스크 기반 융합.

프로젝트의 데이터 계약과 PyTorch 기본 연산으로 새로 작성했다.
공통 CNN 기법을 조합한 연구 기준 모델이며 새로운 임상 기법이라는 주장은 없다.
"""
from __future__ import annotations

import torch
from torch import nn

CODE_VERSION = "1.2.0"
ARCHITECTURE_VERSION = "reviewfusion-cnn-v1"
DECISION_RULE_VERSION = "val-f1-midpoint-v1"
THRESHOLD_RULE = "val_f1_max_ties_lowest_partition_midpoint_float64"
CHANNEL_NAMES = ("II", "V", "PLETH")


class TemporalResidual(nn.Module):
    """시간 해상도를 줄이는 depthwise convolution과 채널 projection."""

    def __init__(self, input_width, output_width, kernel_size, dilation):
        super().__init__()
        self.temporal = nn.Conv1d(
            input_width, input_width, kernel_size, stride=2,
            padding=dilation * (kernel_size - 1) // 2,
            dilation=dilation, groups=input_width, bias=False,
        )
        self.project = nn.Conv1d(input_width, output_width, 1, bias=False)
        self.normalization = nn.GroupNorm(4, output_width)
        self.skip = nn.Conv1d(input_width, output_width, 1, stride=2, bias=False)
        self.activation = nn.SiLU()

    def forward(self, signal):
        transformed = self.project(self.temporal(signal))
        return self.activation(self.normalization(transformed) + self.skip(signal))


class WaveformEncoder(nn.Module):
    """한 채널에서 평균·국소 최댓값을 함께 보존한 짧은 표현을 만든다."""

    def __init__(self, base_width=8, embedding_dim=24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_width, 15, stride=5, padding=7, bias=False),
            nn.GroupNorm(4, base_width), nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            TemporalResidual(base_width, base_width * 2, kernel_size=9, dilation=1),
            TemporalResidual(base_width * 2, base_width * 3, kernel_size=7, dilation=2),
        )
        self.pool_projection = nn.Sequential(
            nn.Linear(base_width * 6, embedding_dim), nn.SiLU(),
        )

    def forward(self, signal):
        features = self.blocks(self.stem(signal))
        pooled = torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=-1)
        return self.pool_projection(pooled)


class ReviewFusionCNN(nn.Module):
    """공유 ECG encoder, 독립 PPG encoder와 명시적인 mask gate.

    B0 호출자는 quality=1을 전달한다. 향후 같은 구조의 B1 비교에서는
    quality 입력만 바꿀 수 있으며 q나 gate를 임상 품질/원인으로 해석하지 않는다.
    가용하지 않은 파형은 encoder에 전달하지 않아 제외 입력의 값이 영향을 주지 않는다.
    """

    def __init__(self, base_width=8, embedding_dim=24, dropout=0.25):
        super().__init__()
        if int(base_width) != base_width or base_width < 4 or base_width % 4:
            raise ValueError("base_width must be a positive multiple of four")
        if int(embedding_dim) != embedding_dim or embedding_dim < 4:
            raise ValueError("embedding_dim must be an integer of at least four")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.base_width = int(base_width)
        self.embedding_dim = int(embedding_dim)
        self.dropout_probability = float(dropout)
        self.ecg_encoder = WaveformEncoder(self.base_width, self.embedding_dim)
        self.ppg_encoder = WaveformEncoder(self.base_width, self.embedding_dim)
        self.gate = nn.Sequential(
            nn.Linear(self.embedding_dim + 4, 12), nn.SiLU(), nn.Linear(12, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, 16), nn.SiLU(),
            nn.Dropout(self.dropout_probability), nn.Linear(16, 1),
        )
        self.register_buffer("channel_identity", torch.eye(3))

    def architecture_config(self):
        return {
            "class": type(self).__name__, "architecture_version": ARCHITECTURE_VERSION,
            "base_width": self.base_width, "embedding_dim": self.embedding_dim,
            "dropout": self.dropout_probability, "channels": list(CHANNEL_NAMES),
            "normalization": "GroupNorm", "temporal_pooling": ["mean", "max"],
            "encoder_design": "strided_stem_residual_depthwise_dilated",
        }

    def forward(self, waveforms, availability, quality=None):
        if waveforms.ndim != 3 or waveforms.shape[1:] != (3, 2500):
            raise ValueError("Expected waveforms with shape [batch,3,2500]")
        if availability.shape != waveforms.shape[:2]:
            raise ValueError("Expected availability with shape [batch,3]")
        if not torch.isfinite(availability).all() or not ((availability == 0) | (availability == 1)).all():
            raise ValueError("Availability must contain only zero or one")
        active = availability.bool()
        if not torch.isfinite(waveforms[active]).all():
            raise ValueError("Active waveform samples must be finite")
        quality = torch.ones_like(availability) if quality is None else quality
        if quality.shape != availability.shape or not torch.isfinite(quality[active]).all():
            raise ValueError("Expected finite quality for available inputs with shape [batch,3]")
        embeddings = waveforms.new_zeros((len(waveforms), 3, self.embedding_dim))
        for channel, encoder in ((0, self.ecg_encoder), (1, self.ecg_encoder), (2, self.ppg_encoder)):
            selected = active[:, channel]
            if selected.any():
                embeddings[selected, channel] = encoder(waveforms[selected, channel:channel + 1])
        # Ignore unavailable q values as well as unavailable waveform values.
        controlled_quality = torch.where(active, quality, torch.zeros_like(quality))
        identity = self.channel_identity.unsqueeze(0).expand(len(waveforms), -1, -1)
        logits = self.gate(torch.cat((embeddings, controlled_quality.unsqueeze(-1), identity), dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~active, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1) * active.to(logits.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        fused = (embeddings * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(fused).squeeze(-1), weights


def channel_dropout(natural_mask, generator, probability=0.15):
    """학습 시 입력 제외 증강. 원래 없던 신호를 만들지 않고 ECG 하나는 남긴다."""
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0,1]")
    if natural_mask.ndim != 2 or natural_mask.shape[1] != 3:
        raise ValueError("Expected natural_mask[batch,3]")
    if not torch.isfinite(natural_mask).all() or not ((natural_mask == 0) | (natural_mask == 1)).all():
        raise ValueError("Natural mask must contain only zero or one")
    if (natural_mask[:, :2].sum(dim=1) < 1).any():
        raise ValueError("At least one natural ECG is required")
    keep = torch.rand(natural_mask.shape, generator=generator, device=natural_mask.device) >= probability
    augmented = natural_mask * keep
    repair_rows = torch.nonzero(augmented[:, :2].sum(dim=1) == 0, as_tuple=True)[0]
    for row in repair_rows.tolist():
        candidates = torch.nonzero(natural_mask[row, :2], as_tuple=True)[0]
        draw = int(torch.randint(len(candidates), (1,), generator=generator, device=natural_mask.device))
        augmented[row, candidates[draw]] = 1
    return augmented
