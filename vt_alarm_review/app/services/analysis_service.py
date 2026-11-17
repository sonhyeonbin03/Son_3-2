"""event 한 건의 로드 -> 전처리/availability -> q -> B1 기본 분석 -> 입력 제외 재분석 오케스트레이션. 오류는 예외 대신 결과 dict의 error로 돌려준다."""
import time
import numpy as np
from app.config import app_config as C
from app.services import vtac_loader as L, signal_processing as SP, quality_service as Q, reanalysis_service as R


def analyze_event(meta_row, bundle):
    """meta_row: load_metadata()의 한 행. 반환 dict: ok, error, ... (모델 입력/label 정보 없음)"""
    t0 = time.time(); out = dict(ok=False, error=None, event=str(meta_row.event), record=str(meta_row.record), split=str(meta_row.split))
    try:
        ev = L.read_event_window(str(meta_row.event), str(meta_row.record))
    except L.WaveformUnavailable as e: out["error"] = f"분석 불가: {e}"; return out
    out.update(raw=ev.raw, units=ev.units, in_header=ev.in_header)
    try: a, pre, reasons, ppg_status = SP.assess_and_preprocess(ev.raw, ev.in_header)
    except Exception as e: out["error"] = f"분석 불가: 신호 전처리 실패 ({type(e).__name__}: {e})"; return out
    out.update(a=a, pre=pre, reasons=reasons, ppg_status=ppg_status, window_meta=dict(record_seconds=[C.SAMPFROM / C.FS, C.SAMPTO / C.FS], fs=C.FS, n_samples=C.N_SAMP))
    if a[0] + a[1] < 1: out["error"] = "분석 불가: ECG II와 V가 모두 사용 불가입니다 (PPG만으로는 분석하지 않습니다)."; return out
    try: q, comps = Q.compute_quality(ev.raw, a, bundle.quality_train_stats)
    except Exception as e: out["error"] = f"분석 불가: 품질(q) 계산 실패 ({type(e).__name__}: {e})"; return out
    out.update(q=q, components=comps)
    try: re = R.reanalyze(bundle, pre, q, a)
    except Exception as e: out["error"] = f"분석 불가: {e}"; return out
    out.update(ok=True, reanalysis=re, base_score=re["base_score"], base_state=re["base_state"], threshold=bundle.threshold, gate_weights=re["base_weights"], elapsed_sec=time.time() - t0)
    return out
