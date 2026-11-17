"""VTaC 메타데이터(경량)와 event 단위 lazy waveform 로딩. 공식 label은 별도 함수로만 읽는다."""
import numpy as np, pandas as pd, wfdb
from dataclasses import dataclass
from app.config import app_config as C


class EventNotFound(Exception): pass
class WaveformUnavailable(Exception): pass


def load_metadata():
    """목록용 경량 DataFrame (label 없음). 컬럼: event, record, split, analyzable, pattern, ppg_unit"""
    lab = pd.read_csv(C.EVENT_LABELS, usecols=["record", "event"]); sp = pd.read_csv(C.SPLIT_CSV)
    sp["split"] = sp["split"].replace({"val": "validation"})
    av = pd.read_csv(C.EVENT_AVAIL, usecols=["event", "in_B0", "a_II", "a_V", "a_PPG", "ppg_unit"])
    df = lab.merge(sp[["event", "split"]], on="event", how="left").merge(av, on="event", how="left")
    df["analyzable"] = df.in_B0.fillna(False).astype(bool)
    df["pattern"] = df.a_II.fillna(0).astype(int).astype(str) + df.a_V.fillna(0).astype(int).astype(str) + df.a_PPG.fillna(0).astype(int).astype(str)
    return df[["event", "record", "split", "analyzable", "pattern", "ppg_unit"]].sort_values("event").reset_index(drop=True)


def load_ground_truth():
    """개발/평가 모드 전용: event -> 공식 dataset label ('True'/'False')."""
    d = pd.read_csv(C.EVENT_LABELS, usecols=["event", "decision"]); return d.set_index("event").decision.astype(str)


@dataclass
class RawEvent:
    event: str
    record: str
    raw: np.ndarray
    in_header: np.ndarray
    units: list


def read_event_window(event, record):
    """선택한 event의 [290 s, 300 s) II / V / PLETH를 읽는다 (물리 단위, non-finite 보존). 파일/헤더 문제는 WaveformUnavailable."""
    base = C.ANN / record / event
    if not base.with_suffix(".hea").exists() or not base.with_suffix(".dat").exists():
        raise WaveformUnavailable(f"waveform 파일 없음: {record}/{event}")
    try:
        hdr = wfdb.rdheader(str(base)); names = [n for n in C.CH_NAMES if n in hdr.sig_name]
        raw = np.full((3, C.N_SAMP), np.nan, np.float32); units = ["", "", ""]; in_hdr = np.array([n in names for n in C.CH_NAMES])
        if names:
            rec = wfdb.rdrecord(str(base), sampfrom=C.SAMPFROM, sampto=C.SAMPTO, channel_names=names, physical=True)
            if rec.fs != C.FS or rec.p_signal.shape != (C.N_SAMP, len(names)):
                raise WaveformUnavailable(f"예상과 다른 파형 형식(fs={rec.fs}, shape={rec.p_signal.shape})")
            for j, n in enumerate(names):
                raw[C.CH_NAMES.index(n)] = rec.p_signal[:, j]; units[C.CH_NAMES.index(n)] = rec.units[j]
    except WaveformUnavailable: raise
    except Exception as e: raise WaveformUnavailable(f"waveform 읽기 실패: {type(e).__name__}: {e}")
    return RawEvent(event, record, raw, in_hdr, units)


def lookup_record(meta, event):
    r = meta.loc[meta.event == event]
    if r.empty: raise EventNotFound(f"존재하지 않는 event ID: {event}")
    return r.iloc[0]
