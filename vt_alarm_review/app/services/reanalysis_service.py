"""입력 제외 재분석 (B2에서 개발한 model sensitivity 정보). 자동 Abstain 정책은 사용하지 않는다."""
import itertools
import numpy as np
from app.config import app_config as C
from app.services.inference_service import infer_masks


def state_of(score, threshold): return C.STATE_ALARM if score >= threshold else C.STATE_FALSE


def valid_exclusion_masks(a):
    """원래 available한 channel의 부분집합 중 ECG(II 또는 V)가 최소 하나 남는 mask (base 제외). 원래 unavailable channel은 복원하지 않는다."""
    a = tuple(int(x) for x in a); out = []
    for m in itertools.product((0, 1), repeat=3):
        if m == a or any(m[k] > a[k] for k in range(3)) or (m[0] + m[1]) < 1: continue
        out.append(m)
    return sorted(out, key=lambda m: (-sum(m), [-x for x in m]))


def condition_name(a, m):
    ex = [C.CH_LABELS[k] for k in range(3) if a[k] > 0 and m[k] == 0]
    return "All inputs" if not ex else " + ".join(ex) + " excluded"


def reanalyze(bundle, pre, q, a, base_score=None):
    """base + 모든 valid 제외 조건을 한 번의 forward로 계산. 반환 rows[0] = baseline."""
    a_t = tuple(int(x) for x in a); masks = [a_t] + valid_exclusion_masks(a_t); p, w = infer_masks(bundle, pre, q, masks); base = float(p[0]); thr = bundle.threshold; base_state = state_of(base, thr); rows = []
    for i, m in enumerate(masks):
        s = float(p[i]); rows.append(dict(condition=condition_name(a_t, m), mask="".join(map(str, m)), score=s, state=state_of(s, thr), delta=(s - base) if i else 0.0, state_changed=bool(i and state_of(s, thr) != base_state),
                                          is_base=(i == 0), w_II=float(w[i, 0]), w_V=float(w[i, 1]), w_PPG=float(w[i, 2])))
    ex = rows[1:]; largest = int(np.argmax([abs(r["delta"]) for r in ex])) + 1 if ex else None
    for i, r in enumerate(rows): r["largest_change"] = bool(largest == i)
    return dict(rows=rows, base_score=base, base_state=base_state, any_state_flip=any(r["state_changed"] for r in ex), n_conditions=len(ex), max_abs_delta=max([abs(r["delta"]) for r in ex], default=0.0),
                base_weights=[rows[0]["w_II"], rows[0]["w_V"], rows[0]["w_PPG"]])
