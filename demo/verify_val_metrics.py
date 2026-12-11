"""val 예측 495행으로 임계값 0.6511과 val 지표를 다시 계산한다 (원자료·가중치 실행 불필요).

    python demo/verify_val_metrics.py

입력: results/b0_seed2027_val/validation_predictions_seed2027.csv
      (학습 실행 b0_20261117T095155Z_d87d216b가 남긴 seed 2027 val 예측, 492건 점수 + ECG 부재 보류 3건)
방법: 학습 코드 1.2.0의 validation_metrics()를 그대로 호출
      = val F1 최대 분할의 두 인접 점수 중간값(float64)을 임계값으로 고른다.
대조: 같은 실행의 validation_report_seed2027.json과 model_binding.json의 임계값.
      (가중치 파일 내부의 해시·버전·임계값 검사는 demo/run_demo.py가 맡는다.)
Test 예측은 이 저장소에 없고 이 스크립트도 읽지 않는다.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review"))
from vt_review.training import validation_metrics  # noqa: E402

RESULTS = ROOT / "results/b0_seed2027_val"
BINDING = ROOT / "vt-migration/jo-baseline/01_CORE/08_REVIEW_WEB/fixed_b0_review/config/model_binding.json"
TOLERANCE = 1e-12


def load_predictions(path=RESULTS / "validation_predictions_seed2027.csv"):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if {row["split"] for row in rows} != {"val"}:
        raise ValueError("val 예측만 사용합니다.")
    return rows


def recompute(rows):
    scored = [row for row in rows if row["score"] not in ("", "None")]
    y = np.array([int(row["official_label"]) for row in scored])
    scores = np.array([float(row["score"]) for row in scored], dtype=np.float64)
    report = validation_metrics(y, scores)
    return report, len(rows), len(rows) - len(scored)


def compare(report, recorded, binding):
    checks = {
        "threshold": (report["threshold_selection"]["midpoint"], recorded["threshold_selection"]["midpoint"]),
        "threshold(model_binding.json)": (report["threshold_selection"]["midpoint"], binding["threshold"]),
        "AUPRC(AP)": (report["auprc"], recorded["auprc"]),
        "AUROC": (report["auroc"], recorded["auroc"]),
        "F1": (report["at_val_threshold"]["f1"], recorded["at_val_threshold"]["f1"]),
    }
    for key in ("tp", "fn", "fp", "tn"):
        checks[key.upper()] = (report["at_val_threshold"][key], recorded["at_val_threshold"][key])
    return {name: (a, b, abs(a - b) <= TOLERANCE) for name, (a, b) in checks.items()}


def main():
    rows = load_predictions()
    report, total, deferred = recompute(rows)
    recorded = json.loads((RESULTS / "validation_report_seed2027.json").read_text(encoding="utf-8"))
    binding = json.loads(BINDING.read_text(encoding="utf-8"))
    results = compare(report, recorded, binding)
    print(f"val 경보 {total}건: 점수 {total - deferred}건, ECG 부재 보류 {deferred}건")
    print(f"{'항목':<30}{'재계산':>22}{'기록값':>22}  일치")
    for name, (a, b, ok) in results.items():
        print(f"{name:<30}{a:>22.12g}{b:>22.12g}  {'O' if ok else 'X'}")
    sel = report["threshold_selection"]
    print(f"\n임계값 규칙: F1 최대 분할의 인접 점수 {sel['lower_score']:.6f}와 {sel['upper_score']:.6f}의 중간값 "
          f"= {sel['midpoint']:.10f} (가장 가까운 점수까지 {sel['minimum_margin']:.4f})")
    ok = all(item[2] for item in results.values())
    print("\n재계산 검사:", "통과" if ok else "실패")
    print("※ val로 best epoch(18)·seed(2027, val AUPRC 최대)·임계값(val F1 최대)을 모두 고른 뒤의 val 지표이므로 낙관적입니다. 일반화 성능은 Test 결과(README 7장)를 보세요.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
