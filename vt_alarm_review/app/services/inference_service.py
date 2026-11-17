"""동결된 B1(B0BasicFusion 구조) checkpoint 추론. 학습/수정 없음. threshold·품질 통계는 checkpoint metadata를 우선한다."""
import hashlib
from dataclasses import dataclass
import numpy as np
import torch, torch.nn as nn
from app.config import app_config as C

EMB = 64


class ModelUnavailable(Exception): pass


def conv_blk(i, o, k, p): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p))


class Enc(nn.Module):
    def __init__(self): super().__init__(); self.f = nn.Sequential(conv_blk(1, 16, 7, 4), conv_blk(16, 32, 7, 4), conv_blk(32, EMB, 5, 2))
    def forward(self, x): return self.f(x).mean(-1)


class FusionNet(nn.Module):
    """B0/B1 학습 시와 동일한 구조 (shared ECG encoder + PPG encoder + availability-aware learned gate + head)."""
    def __init__(self):
        super().__init__()
        self.ecg_enc, self.ppg_enc = Enc(), Enc()
        self.gate = nn.Sequential(nn.Linear(EMB + 1 + 3, 16), nn.ReLU(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(EMB, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        self.register_buffer("chan_id", torch.eye(3))

    def embed(self, ecg_ii, ecg_v, ppg, a):
        B = a.shape[0]; E = torch.zeros(B, 3, EMB, device=a.device, dtype=torch.float32)
        m0, m1, m2 = a[:, 0] > 0, a[:, 1] > 0, a[:, 2] > 0
        xe = torch.cat([ecg_ii[m0], ecg_v[m1]], 0)
        if len(xe):
            ee = self.ecg_enc(xe).float(); n0 = int(m0.sum()); E[m0, 0] = ee[:n0]; E[m1, 1] = ee[n0:]
        if m2.any(): E[m2, 2] = self.ppg_enc(ppg[m2]).float()
        return E

    def forward(self, ecg_ii, ecg_v, ppg, availability, quality):
        a = availability.float(); E = self.embed(ecg_ii, ecg_v, ppg, a)
        with torch.autocast(device_type="cuda", enabled=False):
            gin = torch.cat([E.float(), quality.float().unsqueeze(-1), self.chan_id.unsqueeze(0).expand(a.shape[0], -1, -1)], -1)
            s = self.gate(gin).squeeze(-1).masked_fill(a <= 0, -1e9); w = torch.softmax(s, -1) * (a > 0).float(); w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
            z = (w.unsqueeze(-1) * E).sum(1)
        return self.head(z).squeeze(-1), w


@dataclass
class ModelBundle:
    model: object
    device: str
    threshold: float
    seed: int
    checkpoint_path: str
    checkpoint_hash: str
    quality_train_stats: dict
    best_epoch: int
    val_auprc: float
    n_params: int


def load_model(ckpt_path=None, device=None):
    ckpt_path = ckpt_path or C.B1_CKPT
    try:
        if not ckpt_path.exists(): raise ModelUnavailable(f"모델 checkpoint 없음: {ckpt_path}")
        raw = ckpt_path.read_bytes(); h = hashlib.sha256(raw).hexdigest()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k in ("state_dict", "val_opt_threshold", "seed", "quality_train_stats"):
            if k not in ck: raise ModelUnavailable(f"checkpoint metadata 불일치: '{k}' 없음")
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu"); m = FusionNet(); m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
        n = sum(p.numel() for p in m.parameters())
        if n != C.EXPECTED_PARAMS: raise ModelUnavailable(f"parameter 수 불일치: {n} != {C.EXPECTED_PARAMS}")
        return ModelBundle(m, dev, float(ck["val_opt_threshold"]), int(ck["seed"]), str(ckpt_path), h, ck["quality_train_stats"]["train_only_statistics"], int(ck["best_epoch"]), float(ck["val_auprc"]), n)
    except ModelUnavailable: raise
    except Exception as e: raise ModelUnavailable(f"모델 로드 실패: {type(e).__name__}: {e}")


@torch.no_grad()
def infer_masks(bundle, pre, q, masks):
    """pre: 전처리 신호 3개 list (unavailable=None), q (3,), masks: list of (3,) 0/1 → (score (n,), gate weights (n,3)).
    제외 channel은 입력 0, availability 0, quality 0 (다른 channel은 변경하지 않음)."""
    n = len(masks); T = C.N_SAMP; M = torch.tensor(np.array(masks, np.float32)); sig = [torch.from_numpy(p if p is not None else np.zeros(T, np.float32)).view(1, 1, T) for p in pre]
    xs = [sig[k].expand(n, 1, T) * M[:, k].view(-1, 1, 1) for k in range(3)]; qq = torch.from_numpy(np.asarray(q, np.float32)).view(1, 3) * M; dev = bundle.device
    try:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            lg, w = bundle.model(xs[0].to(dev), xs[1].to(dev), xs[2].to(dev), M.to(dev), qq.to(dev))
        p = torch.sigmoid(lg.float()).cpu().numpy(); w = w.float().cpu().numpy()
    except Exception as e: raise RuntimeError(f"추론 실패: {type(e).__name__}: {e}")
    if not (np.isfinite(p).all() and np.isfinite(w).all()): raise RuntimeError("추론 결과에 NaN/inf")
    return p, w
