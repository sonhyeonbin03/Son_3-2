"""B0/B1 노트북과 동일한 전처리·usable 판정 (동결). 원신호는 수정하지 않는다."""
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from app.config import app_config as C

_E0 = json.load(open(C.E0_PRE_STATS, encoding="utf-8"))
ECG_NORM, ECG_BAND, ECG_ORDER, ECG_CLIP = _E0["norm"], _E0["bandpass_hz"], _E0["bp_order"], _E0["clip_z"]
SOS_ECG = butter(ECG_ORDER, ECG_BAND, btype="band", fs=C.FS, output="sos")
SOS_PPG = butter(C.PPG_ORDER, C.PPG_BAND, btype="band", fs=C.FS, output="sos")


def fill_nf(x):
    x = np.asarray(x, np.float64).copy(); mk = ~np.isfinite(x)
    if mk.any(): x[mk] = np.interp(np.flatnonzero(mk), np.flatnonzero(~mk), x[~mk])
    return x


def pre_ecg(x, lead):
    y = (sosfiltfilt(SOS_ECG, fill_nf(x)) - ECG_NORM[lead]["mean"]) / ECG_NORM[lead]["std"]
    return np.clip(y, -ECG_CLIP, ECG_CLIP).astype(np.float32)


def pre_ppg(x, raw_ptp):
    """returns (signal or None, status in {'mad','std_fallback','flat'})"""
    y = sosfiltfilt(SOS_PPG, fill_nf(x)); y = y - np.median(y); mad = 1.4826 * np.median(np.abs(y)); sd = y.std(); floor = C.PPG_REL_FLOOR * raw_ptp
    if sd < floor: return None, "flat"
    scale, st = (mad, "mad") if mad >= floor else (sd, "std_fallback")
    return np.clip(y / scale, -C.PPG_CLIP, C.PPG_CLIP).astype(np.float32), st


def assess_and_preprocess(raw, in_header):
    """raw (3,T) NaN 보존, in_header (3,) -> availability a(3,), 전처리 신호 pre(3 list; unavailable=None), 사유 reasons, ppg_status"""
    a = np.zeros(3, np.float32); pre = [None, None, None]; reasons = ["", "", ""]; status = ""
    for k in range(3):
        x = raw[k]; fin = np.isfinite(x); nf = int((~fin).sum())
        if not in_header[k]: reasons[k] = "헤더에 해당 신호 없음"; continue
        if nf >= len(x): reasons[k] = "10초 구간 전체가 non-finite"; continue
        ptp = float(x[fin].max() - x[fin].min())
        if ptp <= 0: reasons[k] = "신호가 일정(flat)"; continue
        if nf / len(x) > C.MAX_NONFINITE_FRAC: reasons[k] = f"non-finite 비율 {nf / len(x):.0%} (>10%)"; continue
        if k < 2: pre[k] = pre_ecg(x, C.CH_NAMES[k]); a[k] = 1
        else:
            z, status = pre_ppg(x, ptp)
            if z is None: reasons[k] = "PPG flat/near-flat"
            else: pre[k] = z; a[k] = 1
    return a, pre, reasons, status
