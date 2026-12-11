"""1분 재현 데모: 클론한 저장소만으로 고정 B0 점수와 입력 제외 비교를 다시 계산한다.

사용법 (저장소 루트에서):
    python demo/run_demo.py            # 사람이 읽는 표
    python demo/run_demo.py --json     # 기계 판독용 결과

앱 1.3.0(고정 B0 검토 화면)과 같은 코드 경로를 쓴다:
    VTaC WFDB 읽기 → [290,300)초 자르기 → 대역 통과 필터
    → 정규화(ECG: train 평균·표준편차 고정값, PPG: 이 경보 안의 중앙값·MAD)
    → ReviewFusionCNN(seed 2027) → 고정 임계값 0.6511 → 입력 제외 비교·시간 구간 영향.

포함 자료는 검증(val) 경보 0060de_0560 한 건과 가중치뿐이다. Test 파형은 없다.
기대값(EXPECTED)은 2026-11-17 학습 실행의 validation_predictions_seed2027.csv에 기록된 값이며,
재현 값이 허용 오차를 넘으면 종료 코드 1로 실패한다 (CI가 이 검사를 매 커밋 실행).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = ROOT / "vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review"
sys.path.insert(0, str(APP_ROOT))

from vt_review.data import CHANNELS, filter_event, normalize_filtered, read_event, sha256_file  # noqa: E402
from vt_review.metadata import DataContractError, load_catalog  # noqa: E402
from vt_review.model import (ARCHITECTURE_VERSION, CODE_VERSION, DECISION_RULE_VERSION,  # noqa: E402
                             THRESHOLD_RULE, ReviewFusionCNN)
from vt_review.occlusion import temporal_occlusion  # noqa: E402

DEMO = ROOT / "demo"
DATA_ROOT = DEMO / "vtac_sample"
CHECKPOINT = DEMO / "model/b0_seed2027_best.pt"
BINDING = APP_ROOT / "config/model_binding.json"
RECORD, EVENT = "0060de", "0060de_0560"
# validation_predictions_seed2027.csv (학습 실행 b0_20261117T095155Z_d87d216b)에 기록된 값
EXPECTED = {"score": 0.8887340426445007, "gate": [0.5399610996246338, 0.23900340497493744, 0.22103549540042877],
            "state": "alarm_support", "official_label": 1}
# 앱 1.3.0 브라우저 검증 내보내기(2026-11-23, 로컬 VT_ReviewDesk/v1.3.0/outputs/
# browser_verification_20261123/export_0060de_0560.json)의 입력 조합 excluded=["II"] 점수.
# README·발표 자료의 공개값 0.5809는 이 값의 4자리 표시다.
EXPECTED_WITHOUT_II = 0.580937922000885
TOLERANCE = 1e-5  # 모든 비교에 같은 절대오차만 적용 (상대오차 없음)


def load_fixed_model(checkpoint=CHECKPOINT, binding_path=BINDING):
    """앱 runtime 계약 검사 중 가중치에 관한 부분을 그대로 적용한다.

    검사: 가중치 SHA256, 내부 코드·구조·임계값 규칙 버전, 품질 제어·test 잠금, 구조 설정,
    임계값·전처리 해시(model_binding.json 대조). 전체 앱이 추가로 하는 실행 폴더 manifest·
    VTaC 전체 목록(경보 수 5,037건) 검사는 샘플 1건 데모에서는 하지 않는다.
    """
    import torch
    binding = json.loads(Path(binding_path).read_text(encoding="utf-8"))
    digest = sha256_file(checkpoint)
    if digest != binding["checkpoint_sha256"]:
        raise DataContractError(f"가중치 SHA256 불일치: {digest} != {binding['checkpoint_sha256']}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, expected in (("code_version", CODE_VERSION), ("architecture_version", ARCHITECTURE_VERSION),
                          ("decision_rule_version", DECISION_RULE_VERSION), ("threshold_rule", THRESHOLD_RULE)):
        if saved.get(key) != expected:
            raise DataContractError(f"{key} 불일치: {saved.get(key)} != {expected}")
    if saved.get("quality_mode") != "constant_control" or not saved.get("test_locked"):
        raise DataContractError("B0 품질 제어/test 잠금 계약과 다릅니다.")
    config = saved["model_config"]
    model = ReviewFusionCNN(config["base_width"], config["embedding_dim"], config["dropout"])
    if model.architecture_config() != config:
        raise DataContractError("모델 설정 설명이 실제 구조와 일치하지 않습니다.")
    model.load_state_dict(saved["state_dict"])
    model.eval()
    threshold = float(saved["threshold"])
    if threshold != binding["threshold"]:
        raise DataContractError("임계값이 model_binding.json과 다릅니다.")
    pre_hash = hashlib.sha256(json.dumps(saved["preprocessing"], sort_keys=True).encode()).hexdigest()
    if pre_hash != binding["preprocessing_hash"]:
        raise DataContractError("전처리 해시가 model_binding.json과 다릅니다.")
    return model, saved["preprocessing"], threshold, {"checkpoint_sha256": digest, "preprocessing_hash": pre_hash,
                                                     "seed": saved.get("seed"), "best_epoch": saved.get("best_epoch")}


def load_sample(preprocessing, data_root=DATA_ROOT):
    rows, _ = load_catalog(data_root)
    row = next(r for r in rows if (r["record"], r["event"]) == (RECORD, EVENT))
    event = read_event(data_root, row, preprocessing)
    filtered, mask, _ = filter_event(event, preprocessing)
    return row, normalize_filtered(filtered, mask, preprocessing), mask


def score(model, pre, mask):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(pre)).unsqueeze(0)
    m = torch.from_numpy(np.asarray(mask, dtype=np.float32)).unsqueeze(0)
    with torch.inference_mode():
        logits, weights = model(x, m, torch.ones_like(m))
    return float(torch.sigmoid(logits)[0]), weights[0].numpy().tolist()


def run():
    model, preprocessing, threshold, info = load_fixed_model()
    row, pre, mask = load_sample(preprocessing)
    full_score, gate = score(model, pre, mask)
    combos = []
    available = [i for i in range(3) if mask[i]]
    for size in range(len(available), 0, -1):
        for kept in itertools.combinations(available, size):
            if not any(i < 2 for i in kept):  # ECG가 하나도 없으면 앱도 판단 보류
                continue
            sub = np.zeros(3, dtype=bool)
            sub[list(kept)] = True
            value, _ = score(model, pre, sub)
            combos.append({"inputs": "+".join(CHANNELS[i] for i in kept),
                           "excluded": [CHANNELS[i] for i in available if i not in kept],
                           "score": value,
                           "state": "alarm_support" if value >= threshold else "suspected_false_alarm"})
    occlusion = temporal_occlusion(model, pre, mask, np.ones(3, dtype=np.float32))
    top = sorted(occlusion["intervals"], key=lambda r: -abs(r["delta_score"]))[:3]
    return {"event": EVENT, "split": row["split"], "official_label": row["target"], "model": info,
            "threshold": threshold, "score": full_score, "gate": gate,
            "state": "alarm_support" if full_score >= threshold else "suspected_false_alarm",
            "combinations": combos,
            "top_intervals": [{k: r[k] for k in ("channel", "start_seconds", "end_seconds", "delta_score")} for r in top],
            "perturbation_count": occlusion["perturbation_count"]}


def check(result):
    errors = []
    if abs(result["score"] - EXPECTED["score"]) > TOLERANCE:
        errors.append(f"전체 점수 {result['score']:.10f} != 기대 {EXPECTED['score']:.10f}")
    if not np.allclose(result["gate"], EXPECTED["gate"], rtol=0, atol=TOLERANCE):
        errors.append(f"게이트 가중치 {result['gate']} != 기대 {EXPECTED['gate']}")
    if result["state"] != EXPECTED["state"]:
        errors.append(f"판정 {result['state']} != 기대 {EXPECTED['state']}")
    without_ii = next(c for c in result["combinations"] if c["excluded"] == ["II"])
    if abs(without_ii["score"] - EXPECTED_WITHOUT_II) > TOLERANCE:
        errors.append(f"ECG II 제외 점수 {without_ii['score']:.10f} != 앱 검증 기록 {EXPECTED_WITHOUT_II:.10f}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="JSON으로 출력")
    args = parser.parse_args(argv)
    result = run()
    errors = check(result)
    result["reproduced"] = not errors
    result["errors"] = errors
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        label = {"alarm_support": "VT 경보 지지", "suspected_false_alarm": "오경보 의심"}
        print(f"경보 {result['event']} ({result['split']}, 공식 라벨 {'실제 VT' if result['official_label'] else '오경보'})")
        print(f"가중치 SHA256 {result['model']['checkpoint_sha256'][:12]}… 확인 · seed {result['model']['seed']} · 임계값 {result['threshold']:.4f}")
        print(f"\n전체 입력 점수: {result['score']:.4f} → {label[result['state']]}")
        print("\n입력 조합                점수     판정")
        for c in result["combinations"]:
            print(f"  {c['inputs']:<20} {c['score']:.4f}  {label[c['state']]}")
        print(f"\n시간 구간 영향 상위 3 (1초 창, 0.5초 간격, {result['perturbation_count']}회 대체):")
        for r in result["top_intervals"]:
            print(f"  {r['channel']:<6} {r['start_seconds']:+.1f}~{r['end_seconds']:+.1f}초  점수 변화 {r['delta_score']:+.4f}")
        print("\n재현 검사:", "통과 (학습·앱 검증 기록값과 절대오차 1e-5 이내)" if not errors else "실패")
        for e in errors:
            print("  -", e)
        print("\n※ 보정되지 않은 연구용 점수이며 진단이 아닙니다.")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
