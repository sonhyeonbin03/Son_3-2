"""규칙 기반 channel quality q (B1에서 동결). 계산식·상수·Train 매핑 통계는 B1 notebook/checkpoint와 동일하다."""
import numpy as np
from scipy.signal import welch
from app.config import app_config as C
from app.services.signal_processing import fill_nf

FHI = {0: 40.0, 1: 40.0, 2: 8.0}
COMPONENT_LABELS = dict(finite="finite (유한 sample 비율)", longconst="long constant (장시간 동일값)", flat="flatness", extreme="extreme repeat (포화/반복)",
                        drift="baseline drift", hf="HF noise", puls="PPG pulsatility")


def _run_const_ratio(x, L=250):
    ch = np.r_[True, np.diff(x) != 0, True]; idx = np.flatnonzero(ch); lens = np.diff(idx); return float(lens[lens >= L].sum() / len(x))


def raw_components(raw_ch, k):
    nf = int((~np.isfinite(raw_ch)).sum()); x = fill_nf(raw_ch); xd = x - x.mean(); f, P = welch(xd, fs=C.FS, nperseg=1024); fhi = FHI[k]
    seg = x.reshape(10, -1); sp = seg.max(1) - seg.min(1); wp = x.max() - x.min()
    d = dict(finite=1 - nf / len(x), longconst=_run_const_ratio(x), flat=float((sp <= 1e-3 * wp).mean()), extreme=float(max((x == x.max()).mean(), (x == x.min()).mean())),
             drift=float(P[f < 0.5].sum() / max(P[f <= fhi].sum(), 1e-30)), hf=float(P[f > fhi].sum() / max(P[f >= 0.5].sum(), 1e-30)))
    if k == 2:
        band = (f >= 0.5) & (f <= 8); sel = (f >= 0.5) & (f <= 4); f0 = f[sel][np.argmax(P[sel])]; near = (np.abs(f - f0) <= 0.3) | (np.abs(f - 2 * f0) <= 0.3)
        d["puls"] = float(P[near & band].sum() / max(P[band].sum(), 1e-30))
    return d


def subscores(d, st):
    hi = lambda x, a, b: 1 - float(np.clip((x - a) / max(b - a, 1e-12), 0, 1))
    s = dict(finite=float(np.clip((d["finite"] - 0.90) / 0.10, 0, 1)), longconst=1 - float(np.clip(d["longconst"] / 0.5, 0, 1)), flat=1 - float(np.clip(d["flat"] / 0.5, 0, 1)),
             extreme=1 - float(np.clip((d["extreme"] - 0.01) / 0.09, 0, 1)), drift=hi(d["drift"], st["drift"]["p50"], st["drift"]["p99"]), hf=hi(d["hf"], st["hf"]["p50"], st["hf"]["p99"]))
    if "puls" in d: s["puls"] = float(np.clip((d["puls"] - st["puls"]["p01"]) / max(st["puls"]["p50"] - st["puls"]["p01"], 1e-12), 0, 1))
    return s


def compute_quality(raw, a, train_stats):
    """raw (3,T), a (3,), train_stats = checkpoint의 quality_train_stats['train_only_statistics']
    -> q (3,), components {ch: {name: (raw_value, subscore)} or None}"""
    q = np.zeros(3, np.float32); comps = {}
    for k in range(3):
        if a[k] <= 0: comps[C.CH_NAMES[k]] = None; continue
        d = raw_components(raw[k], k); s = subscores(d, train_stats[C.CH_NAMES[k]]); q[k] = float(np.exp(np.mean(np.log(np.clip(list(s.values()), 0.01, 1)))))
        comps[C.CH_NAMES[k]] = {n: (d[n], s[n]) for n in s}
    return q, comps
