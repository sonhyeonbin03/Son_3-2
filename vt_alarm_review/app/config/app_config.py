"""VT Alarm Review 앱 설정. 모델·q·threshold는 동결된 B1 checkpoint metadata를 우선하며 여기서 수정하지 않는다."""
from pathlib import Path

APP_VERSION = "VT Review Prototype v1.0.0"
PROJ = Path(__file__).resolve().parents[2]                                   # .../vt_alarm_review
VTAC = PROJ / "data" / "vtac_v1_1" / "vtac-1.1"                             # 원본 (읽기 전용)
ANN = VTAC / "annotated_waveforms"

# ---- 모델 (UI 시연용 단일 checkpoint) ----
MODEL_NAME = "B1 Quality Fusion"
MODEL_SEED = 2027                                                            # B1 3-seed 중 Validation AUPRC 최고 seed (시연 편의 선택)
B1_CKPT = PROJ / "checkpoints" / "b1_quality_fusion" / f"b1_quality_seed{MODEL_SEED}_best.pt"
EXPECTED_PARAMS = 31778
MODEL_NOTE_EN = "UI demonstration uses one fixed B1 checkpoint (seed 2027). Official experimental results are reported across all three seeds."
MODEL_NOTE_KO = "UI 시연은 고정된 B1 checkpoint 한 개(seed 2027)를 사용합니다. 공식 실험 결과는 세 seed 전체로 보고됩니다."

# ---- 신호/전처리 (B0/B1과 동일, 동결) ----
FS, WIN_SEC, T0_SEC = 250, 10.0, 300.0
N_SAMP = int(FS * WIN_SEC); SAMPFROM, SAMPTO = int((T0_SEC - WIN_SEC) * FS), int(T0_SEC * FS)
CH_NAMES = ["II", "V", "PLETH"]; CH_LABELS = ["ECG II", "ECG V", "PPG"]
MAX_NONFINITE_FRAC = 0.10
PPG_BAND, PPG_ORDER, PPG_CLIP, PPG_REL_FLOOR = (0.5, 8.0), 4, 10.0, 1e-4
E0_PRE_STATS = PROJ / "results" / "b0_ecg" / "preprocess_train_stats.json"    # ECG 대역/정규화(E0 Train 고정값)

# ---- 데이터/결과 경로 ----
EVENT_LABELS = VTAC / "event_labels.csv"; SPLIT_CSV = VTAC / "benchmark_data_split.csv"
EVENT_AVAIL = PROJ / "results" / "b0_basic_fusion" / "event_availability.csv"
B1_SAVED_PRED = PROJ / "results" / "b1_quality_fusion" / f"b1_validation_predictions_seed{MODEL_SEED}.csv"
QUALITY_COMPONENTS = PROJ / "results" / "b1_quality_fusion" / "quality_components_by_event.csv"
FINAL_TEST_SUMMARY = PROJ / "results" / "final_test" / "final_test_summary.json"
REVIEW_DIR = PROJ / "review_data"; REVIEW_DB = REVIEW_DIR / "vt_review.db"; DEMO_CSV = REVIEW_DIR / "demo_events.csv"

# ---- UI 기본값 ----
SHOW_GROUND_TRUTH = False          # 개발/평가 모드에서만 사용자가 켠다
DEMO_MODE = True
BOUNDARY_MARGIN = 0.10             # 표시 전용: |score - threshold| < margin 이면 "decision boundary에 가까움" (자동 보류 아님)
STATE_ALARM, STATE_FALSE = "Alarm Support", "Suspected False Alarm"
REVIEW_STATUSES = ["미검토", "검토 중", "검토 완료"]
ASSESSMENTS = ["선택 안 함", "VT 경보로 보임", "False VT 경보로 의심", "판단 어려움"]
DISCLAIMER = "본 시스템은 저장된 경보의 검토를 돕기 위한 연구용 시제품이며, 의료진의 진단이나 치료 판단을 대신하지 않습니다."
Q_NOTE = "품질 지표는 신호의 기술적 상태를 나타내며, VT 여부나 진단 정확도를 의미하지 않습니다."
GATE_NOTE = "모델 내부에서 각 입력 신호가 융합된 상대적 비중입니다. 임상적 중요도를 의미하지 않습니다."
SCORE_NOTE = "모델 점수는 확률이 아닙니다. '오경보 쪽으로 판단'은 환자가 정상이라는 뜻이 아니라 VT 경보가 맞지 않았을 가능성을 뜻합니다."

# ---- 화면 표시용 한글 매핑 (저장값/로직 값은 그대로 두고 표시만 바꾼다) ----
STATE_KO = {STATE_ALARM: "VT 경보 쪽으로 판단", STATE_FALSE: "오경보 쪽으로 판단"}
STATE_DESC_KO = {STATE_ALARM: "현재 ECG·PPG 신호를 기준으로 AI가 이 경보를 실제 VT 경보 쪽으로 판단했습니다.", STATE_FALSE: "현재 ECG·PPG 신호를 기준으로 AI가 이 경보를 오경보 쪽으로 판단했습니다."}
ASSESSMENT_KO = {"False VT 경보로 의심": "오경보로 의심"}           # DB에는 기존 값 그대로 저장, 화면에서만 바꿔 보여준다
DEMO_KO = {"A": "모든 신호 정상 · 결과 안정", "B": "PPG 신호 없음", "C": "ECG 한 채널 없음", "D": "신호 상태 낮음", "E": "입력 제외 시 점수 변화 큼", "F": "입력 제외 시 분석 결과 바뀜"}
QUALITY_GOOD, QUALITY_FAIR = 0.85, 0.60                          # 표시용 구간 (모델 추론과 무관)
def quality_label(q): return "양호" if q >= QUALITY_GOOD else ("보통" if q >= QUALITY_FAIR else "낮음")
