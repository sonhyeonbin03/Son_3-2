"""01_vt_data_audit.ipynb 생성 스크립트 (nbformat). 실행: python gen_01_vt_data_audit.py
노트북은 VTaC v1.1 원본을 읽기만 한다. 모델 학습/전처리 산출물은 만들지 않는다."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
NB_PATH = HERE.parent / "01_vt_data_audit.ipynb"

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
# 01. VTaC v1.1 데이터 감사 (Data Audit)

**목적**: 모델링 전에 실제 VTaC v1.1 파일의 라벨·공식 분할·샘플링 레이트·신호명·ECG 유도 조합·PPG 제공률·경보 직전 10초 확보 여부·기초 품질 통계·누수 가능성을 확인한다.

**원칙**
- 원본 `data/vtac_v1_1/vtac-1.1/`는 **읽기만** 한다. 감사 산출물은 `audit_outputs/01_vt_data_audit/`에만 저장한다.
- 모델 학습, baseline, filtering, normalization, SQI 공식 확정, 02 Notebook은 **이번 단계에 없다**.
- 설계 문서(v0.1)의 숫자는 *기대값*일 뿐이다. 불일치하면 **실제 데이터를 우선**한다.
- 자동 제외는 하지 않는다(통계만 기록). ECG 유도 A/B 규칙은 이 결과를 본 뒤에 정한다.
- Test 분할은 *개수·제공률 기술*에만 쓰고, 어떤 규칙·임계값 결정에도 쓰지 않는다. 의사결정 근거는 Train(필요 시 Validation)만 쓴다.
""")

md("## 0. 설정과 경로")
code('''
from pathlib import Path
import json, collections, warnings
import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 80)

PROJ = Path.cwd()
if not (PROJ / "data").exists():          # 프로젝트 루트에서 실행한 경우
    PROJ = PROJ / "vt_alarm_review"
DATA = PROJ / "data" / "vtac_v1_1" / "vtac-1.1"
ANN = DATA / "annotated_waveforms"
OUT = PROJ / "audit_outputs" / "01_vt_data_audit"     # 원본 폴더 밖
OUT.mkdir(parents=True, exist_ok=True)
assert DATA.exists() and ANN.exists(), "데이터 경로 없음"

# 설계 문서 v0.1의 기대값 (정답으로 가정하지 않고 실제 파일과 비교만 한다)
EXPECT = dict(total=5037, true=1441, false=3596,
              split={"train": (4060, 1163, 2897), "validation": (495, 141, 354), "test": (482, 137, 345)},
              records={"train": 1808, "validation": 226, "test": 226})
WIN_SEC = 10.0
# 경보 시점: 헤더/CSV에는 없다. 근거 = PhysioNet VTaC v1.1 공식 페이지의 서술
# ("6-minute segment ... 5 minutes preceding the alarm onset and 1 minute following ... alarm onset is at the end of the 5 minute mark").
# VTaC v1.1 dataset-defined alarm onset = 300 s (데이터셋 공식 정의). 파일 내부에는 경보 표지가 없어 독립 검증은 못 하고, 길이(sig_len == 360 s)만 데이터로 교차확인한다.
T0_SEC = 300.0
print("DATA:", DATA)
print("wfdb", wfdb.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)
''')

md("""
## 1. 파일 구성 확인
`.hea` / `.dat` 존재 여부와 용량. 다운로드가 덜 끝났다면 여기서 부족분이 드러난다(이후 단계는 존재하는 event만 사용하고 누락을 따로 센다).
""")
code('''
files = [p for p in ANN.rglob("*") if p.is_file()]
ext = collections.Counter(p.suffix for p in files)
size_gb = sum(p.stat().st_size for p in files) / 1024**3
print("annotated_waveforms 파일 수:", len(files), dict(ext), f"| {size_gb:.2f} GB")
print("record 폴더 수:", len({p.parent.name for p in files}))
for name in ["event_labels.csv", "benchmark_data_split.csv", "event_label_per_annotator.csv", "RECORDS", "LICENSE.txt"]:
    p = DATA / name
    print(f"{name:32s} exists={p.exists()}  bytes={p.stat().st_size if p.exists() else None}")
print("waveforms/ (미라벨, 비다운로드 대상) 폴더 존재:", (DATA / "waveforms").exists())
''')

md("""
## 2. 라벨 감사 (`event_labels.csv`)
전체 event, True/False, 결측, 중복, 충돌. 변수: `lab`(event 단위 최종 라벨, columns = record, event, decision).
""")
code('''
lab = pd.read_csv(DATA / "event_labels.csv", dtype=str)
print("columns:", lab.columns.tolist(), "| rows:", len(lab))
lab["decision_norm"] = lab["decision"].str.strip().str.upper()
print(lab["decision_norm"].value_counts(dropna=False).to_string())

missing_mask = lab[["record", "event", "decision"]].isna().any(axis=1) | ~lab["decision_norm"].isin(["TRUE", "FALSE"])
dup_event = lab[lab.duplicated("event", keep=False)]
dup_full = lab[lab.duplicated(["record", "event", "decision_norm"], keep=False)]
conf = lab.groupby("event")["decision_norm"].nunique()
conflict_events = conf[conf > 1].index.tolist()
bad_prefix = lab[~lab.apply(lambda r: str(r["event"]).startswith(str(r["record"]) + "_"), axis=1)]

n_true = int((lab["decision_norm"] == "TRUE").sum()); n_false = int((lab["decision_norm"] == "FALSE").sum())
print(f"\\n전체 event rows {len(lab)} | unique event {lab['event'].nunique()} | unique record {lab['record'].nunique()}")
print(f"True VT {n_true} | False VT {n_false} | missing/invalid {int(missing_mask.sum())}")
print(f"중복 event rows {len(dup_event)} | 완전 중복 rows {len(dup_full)} | 라벨 충돌 event {len(conflict_events)} | event-record 접두사 불일치 {len(bad_prefix)}")
print("설계 기대값 대비:", dict(total=(len(lab), EXPECT['total']), true=(n_true, EXPECT['true']), false=(n_false, EXPECT['false'])))
label_audit = dict(rows=len(lab), unique_events=int(lab["event"].nunique()), unique_records=int(lab["record"].nunique()),
                   true=n_true, false=n_false, missing=int(missing_mask.sum()), duplicate_event_rows=len(dup_event),
                   conflict_events=len(conflict_events), prefix_mismatch=len(bad_prefix))
''')

md("""
### 2-1. 주석자별 라벨 (`event_label_per_annotator.csv`) — 참고용
최종 라벨이 어떻게 만들어졌는지 구조만 확인한다. 라벨을 바꾸거나 재정의하지 않는다.
""")
code('''
ann = pd.read_csv(DATA / "event_label_per_annotator.csv", dtype=str)
ann["decision_norm"] = ann["decision"].str.strip().str.upper()
ann["adj"] = ann["is_adjudication"].str.strip().str.upper() == "TRUE"
print("columns:", ann.columns.tolist(), "| rows:", len(ann), "| unique event:", ann["event"].nunique())
print("주석자 수:", ann["annotator"].nunique(), "| event당 주석 행 수 분포:", ann.groupby("event").size().value_counts().sort_index().to_dict())
print("adjudication 행:", int(ann["adj"].sum()))
final = lab.set_index("event")["decision_norm"]
non_adj = ann[~ann["adj"]]
dis = non_adj.groupby("event")["decision_norm"].nunique()
print("주석자 간 불일치 event(비-adjudication 기준):", int((dis > 1).sum()))
adj = ann[ann["adj"]].drop_duplicates("event").set_index("event")["decision_norm"]
common = adj.index.intersection(final.index)
print("adjudication 행과 최종 라벨 일치:", int((adj.loc[common] == final.loc[common]).sum()), "/", len(common))
print("최종 라벨에 없는 주석 event:", len(set(ann["event"]) - set(lab["event"])), "| 주석 없는 최종 라벨 event:", len(set(lab["event"]) - set(ann["event"])))
''')

md("""
## 3. 공식 분할 감사 (`benchmark_data_split.csv`)
Train / Validation / Test 별 event·True·False·record 수. **새 random split은 만들지 않는다.**
""")
code('''
spl = pd.read_csv(DATA / "benchmark_data_split.csv", dtype=str)
print("columns:", spl.columns.tolist(), "| rows:", len(spl), "| 원본 split 값:", spl["split"].value_counts().to_dict())
spl["split"] = spl["split"].str.strip().str.lower().replace({"val": "validation"})   # 파일의 이름 'val'을 보고용 이름으로만 정규화
assert set(spl["split"]) == {"train", "validation", "test"}, set(spl["split"])

m = spl.merge(lab[["event", "record", "decision_norm"]], on="event", how="outer", suffixes=("_split", "_label"), indicator=True)
print("merge 결과:", m["_merge"].value_counts().to_dict(), "(both 이외가 있으면 split/label 파일 불일치)")
rec_mismatch = m[(m["_merge"] == "both") & (m["record_split"] != m["record_label"])]
print("split과 label의 record 불일치 event:", len(rec_mismatch))

df = m[m["_merge"] == "both"].copy()
df["record"] = df["record_label"]
df["is_true"] = (df["decision_norm"] == "TRUE").astype(int)
rows = []
for s in ["train", "validation", "test"]:
    d = df[df["split"] == s]
    t, f = int(d["is_true"].sum()), int((1 - d["is_true"]).sum())
    exp = EXPECT["split"][s]
    rows.append(dict(split=s, events=len(d), true=t, false=f, records=d["record"].nunique(),
                     expect_events=exp[0], expect_true=exp[1], expect_false=exp[2], expect_records=EXPECT["records"][s],
                     match=(len(d), t, f, d["record"].nunique()) == (exp[0], exp[1], exp[2], EXPECT["records"][s])))
split_table = pd.DataFrame(rows)
print(split_table.to_string(index=False))
split_of = df.set_index("event")["split"]
''')

md("""
## 4. WFDB 헤더 전수 조사
`rdheader`로 모든 event의 헤더만 읽는다(`.dat`는 읽지 않음). 변수: `hdr` (event 1행; fs, sig_len, n_sig, sig_name, units 등).
읽기 실패는 `err` 열에 그대로 남긴다(숨기지 않음).
""")
code('''
rows = []
for ev, rec in zip(lab["event"], lab["record"]):
    base = ANN / rec / ev
    if not (base.with_suffix(".hea").exists() and base.with_suffix(".dat").exists()):
        rows.append(dict(event=ev, record=rec, err="MISSING_FILE(.hea/.dat)"))
        continue
    try:
        h = wfdb.rdheader(str(base))
        rows.append(dict(event=ev, record=rec, fs=h.fs, sig_len=h.sig_len, n_sig=h.n_sig,
                         sig_name=tuple(h.sig_name), units=tuple(h.units), fmt=tuple(h.fmt),
                         comments=" | ".join(h.comments) if h.comments else "", err=""))
    except Exception as e:
        rows.append(dict(event=ev, record=rec, err=f"{type(e).__name__}: {e}"))
hdr = pd.DataFrame(rows)
hdr["split"] = hdr["event"].map(split_of)
hdr["label"] = hdr["event"].map(lab.set_index("event")["decision_norm"])
ok = hdr[hdr["err"] == ""]
print("헤더 읽기 성공:", len(ok), "/", len(hdr), "| 실패/누락:", int((hdr["err"] != "").sum()))
print(hdr[hdr["err"] != ""]["err"].str.split(":").str[0].value_counts().to_dict())
''')

md("### 4-1. Sampling rate / 기록 길이")
code('''
fs_counts = ok["fs"].value_counts().to_dict()
len_counts = ok["sig_len"].value_counts().to_dict()
print("unique sampling rate:", fs_counts, "| 250 Hz가 아닌 event:", int((ok["fs"] != 250).sum()))
print("sig_len 분포(상위):", dict(list(len_counts.items())[:6]), "| unique:", len(len_counts))
print("sig_len/fs (초) 분포:", (ok["sig_len"] / ok["fs"]).round(3).value_counts().head(6).to_dict())
print("6분(360 s) 기록이 아닌 event:", int(((ok["sig_len"] / ok["fs"]).round(3) != 360.0).sum()))
print("예외 record(250 Hz 아님 또는 360 s 아님) 예시:")
print(ok[(ok["fs"] != 250) | ((ok["sig_len"] / ok["fs"]).round(3) != 360.0)][["event", "fs", "sig_len", "n_sig"]].head(10).to_string(index=False))
print("헤더 comments 비어있지 않은 event:", int((ok["comments"] != "").sum()))
''')

md("""
## 5. Signal name 감사
실제 존재하는 신호명과 빈도. 분류용 집합은 *표준 유도명 목록*일 뿐이며, 어디에도 속하지 않는 이름은 `other`로 **그대로 출력**해 놓치지 않게 한다.
""")
code('''
name_events = collections.Counter(n for t in ok["sig_name"] for n in set(t))
name_channels = collections.Counter(n for t in ok["sig_name"] for n in t)
print("신호명별 event 수 (전체", len(ok), "건):")
print(pd.DataFrame({"events": pd.Series(name_events), "channels": pd.Series(name_channels)}).sort_values("events", ascending=False).to_string())
unit_by_name = collections.defaultdict(collections.Counter)
for names, units in zip(ok["sig_name"], ok["units"]):
    for n, u in zip(names, units):
        unit_by_name[n][u] += 1
print("\\n신호명별 단위:", {k: dict(v) for k, v in unit_by_name.items()})
dup_name_events = int(sum(len(set(t)) != len(t) for t in ok["sig_name"]))
print("같은 event 안에 동일 신호명이 반복되는 event:", dup_name_events)

ECG_KNOWN = {"I", "II", "III", "AVR", "AVL", "AVF", "V", "V1", "V2", "V3", "V4", "V5", "V6", "MCL", "MCL1"}
PPG_KNOWN = {"PLETH", "PPG"}
ABP_KNOWN = {"ABP", "ART"}
def kind(n):
    u = n.upper()
    return "ECG" if u in ECG_KNOWN else "PPG" if u in PPG_KNOWN else "ABP" if u in ABP_KNOWN else "other"
print("\\n분류 결과 이름:", {n: kind(n) for n in sorted(name_events)})
print("other로 분류된 이름:", sorted(n for n in name_events if kind(n) == "other"))
''')

md("""
## 6. ECG lead 조합
event별 ECG 유도 개수와 조합(헤더 순서 보존 / 순서 무시). **ECG A/B 규칙은 아직 정하지 않는다.**
""")
code('''
ok = ok.copy()
ok["ecg_leads"] = ok["sig_name"].map(lambda t: tuple(n for n in t if kind(n) == "ECG"))
ok["ecg_n"] = ok["ecg_leads"].map(len)
ok["ecg_set"] = ok["ecg_leads"].map(lambda t: tuple(sorted(t)))
ok["has_ppg"] = ok["sig_name"].map(lambda t: any(kind(n) == "PPG" for n in t))
ok["has_abp"] = ok["sig_name"].map(lambda t: any(kind(n) == "ABP" for n in t))
ok["n_other"] = ok["sig_name"].map(lambda t: sum(kind(n) == "other" for n in t))

n = len(ok)
cnt = ok["ecg_n"].value_counts().sort_index()
print("ECG 유도 개수 분포:", cnt.to_dict())
print(f"ECG 0개 {int((ok.ecg_n==0).sum())} | 1개 {int((ok.ecg_n==1).sum())} | 2개 {int((ok.ecg_n==2).sum())} | 3개 이상 {int((ok.ecg_n>=3).sum())}")
print("\\nTop ECG 조합 (순서 무시):")
print(ok["ecg_set"].value_counts().head(12).to_string())
print("\\nTop ECG 조합 (헤더 순서 보존):")
print(ok["ecg_leads"].value_counts().head(8).to_string())
print("\\n전체 신호 구성(상위 10):")
print(ok["sig_name"].value_counts().head(10).to_string())
print("\\n분할 x ECG 개수:")
print(pd.crosstab(ok["split"], ok["ecg_n"]).to_string())
''')

md("""
## 7. PPG / PLETH 제공률과 label shortcut 가능성
제공률 전체 / 분할별 / 라벨별. 가용성 자체가 라벨을 예측하는지(`AUROC of availability-only score`)를 **Train과 Validation에서만** 본다(Test는 쓰지 않음).
""")
code('''
def rate_table(by):
    g = ok.groupby(by)["has_ppg"].agg(events="size", ppg="sum")
    g["ppg_rate"] = (g["ppg"] / g["events"]).round(4)
    return g
print(f"전체 PPG 제공: {int(ok.has_ppg.sum())}/{len(ok)} = {ok.has_ppg.mean():.4f}")
print("\\n분할별:\\n", rate_table("split").to_string())
print("\\n라벨별:\\n", rate_table("label").to_string())
print("\\n분할 x 라벨:\\n", rate_table(["split", "label"]).to_string())

def auc_binary(score, y):
    s = np.asarray(score, float); y = np.asarray(y, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean(); eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)

feat = {"has_ppg": ok["has_ppg"].astype(int), "has_abp": ok["has_abp"].astype(int),
        "ecg_n": ok["ecg_n"], "n_sig": ok["n_sig"], "sig_len": ok["sig_len"], "fs": ok["fs"]}
y = (ok["label"] == "TRUE").astype(int)
rows = []
for name, s in feat.items():
    r = {"feature": name}
    for sp in ["train", "validation"]:
        mk = (ok["split"] == sp).values
        r[f"AUROC_{sp}"] = round(auc_binary(s[mk], y[mk]), 4)
    rows.append(r)
print("\\n가용성/메타 특성만으로 만든 점수의 AUROC (0.5 = 정보 없음; Test 미사용):")
print(pd.DataFrame(rows).to_string(index=False))
t = ok[ok["split"] == "train"]
ct = pd.crosstab(t["has_ppg"], t["label"])
print("\\nTrain: PPG 제공 x 라벨\\n", ct.to_string())
a, b, c, d = ct.loc[True, "TRUE"], ct.loc[True, "FALSE"], ct.loc[False, "TRUE"], ct.loc[False, "FALSE"]
print("Train odds ratio (Haldane 보정):", round(((a + .5) * (d + .5)) / ((b + .5) * (c + .5)), 3))
print("\\nTrain: PPG 제공 여부별 True 비율:", t.groupby("has_ppg")["label"].apply(lambda s: round((s == "TRUE").mean(), 4)).to_dict())
''')

md("""
## 8. 경보 직전 10초 `[t0-10s, t0)` 확보 확인 및 기초 품질 통계
- 기대 sample = `round(10*fs)` (250 Hz → 2,500). `t0 = 300 s` (**VTaC v1.1 dataset-defined alarm onset = 300 s**: 경보 전 5분 + 후 1분. 파일에 경보 표지가 없어 공식 정의를 따른 값이며 파형으로 독립 확인한 것은 아니다), 따라서 `sampfrom = round(t0*fs) - 2500`, `sampto = round(t0*fs)`(끝 제외).
- 경보 **이후** 샘플은 읽지 않는다(`sampto = t0`).
- 품질은 **기술 통계만** 기록하고 어떤 것도 자동 제외하지 않는다. (SQI 공식은 아직 확정하지 않음.)
- `p_signal`은 헤더의 gain/baseline으로 변환된 물리 단위 값이며, ADC 결측값은 NaN으로 나타난다.
""")
code('''
def longest_run(x):
    if x.size == 0: return 0
    brk = np.flatnonzero(np.r_[True, np.diff(x) != 0, True])
    return int(np.diff(brk).max())

win_rows, ch_rows, win_err = [], [], []
for r in ok.itertuples():
    fs = int(r.fs)
    need = int(round(WIN_SEC * fs))
    sto = int(round(T0_SEC * fs)); sfrom = sto - need
    rec = dict(event=r.event, fs=fs, expected=need, sampfrom=sfrom, sampto=sto, sig_len=int(r.sig_len),
               window_in_range=(sfrom >= 0 and sto <= int(r.sig_len)), actual=0, usable=False, err="")
    if not rec["window_in_range"]:
        rec["err"] = "window outside record"
        win_rows.append(rec); continue
    try:
        x = wfdb.rdrecord(str(ANN / r.record / r.event), sampfrom=sfrom, sampto=sto, physical=True)
        P = x.p_signal
        rec["actual"] = int(P.shape[0]); rec["usable"] = (P.shape[0] == need and P.shape[1] == r.n_sig)
        for j, nm in enumerate(x.sig_name):
            v = P[:, j].astype(float)
            fin = np.isfinite(v); vf = v[fin]
            mx = vf.max() if vf.size else np.nan; mn = vf.min() if vf.size else np.nan
            ch_rows.append(dict(event=r.event, name=nm, kind=kind(nm), n=v.size, n_nan=int(np.isnan(v).sum()), n_inf=int(np.isinf(v).sum()),
                                nonfinite_frac=float((~fin).mean()), ptp=float(mx - mn) if vf.size else np.nan, std=float(vf.std()) if vf.size else np.nan,
                                absmax=float(np.abs(vf).max()) if vf.size else np.nan,
                                longest_run=longest_run(v), at_max_frac=float((vf == mx).mean()) if vf.size else np.nan,
                                at_min_frac=float((vf == mn).mean()) if vf.size else np.nan))
    except Exception as e:
        rec["err"] = f"{type(e).__name__}: {e}"; win_err.append((r.event, rec["err"]))
    win_rows.append(rec)

win = pd.DataFrame(win_rows); ch = pd.DataFrame(ch_rows)
win["split"] = win["event"].map(split_of); win["label"] = win["event"].map(lab.set_index("event")["decision_norm"])
print("10초 구간 확보 가능:", int(win.usable.sum()), "/", len(win), "| 불가:", int((~win.usable).sum()), "| 읽기 오류:", len(win_err))
print("expected 값:", win["expected"].value_counts().to_dict(), "| actual 값(상위):", win["actual"].value_counts().head(5).to_dict())
print("구간이 기록 범위 밖:", int((~win.window_in_range).sum()), "| 경계(sampto == sig_len) 사례:", int((win.sampto == win.sig_len).sum()))
print("분할별 usable:", win.groupby("split")["usable"].agg(["sum", "size"]).to_dict("index"))
print(win[~win.usable].head(10).to_string(index=False))
''')
code('''
# 비정상 정황 통계 (자동 제외 없음). 기준값은 '보고용 서술자'일 뿐 품질 판정 기준이 아니다.
ch["flat_full"] = ch["ptp"] == 0
ch["run_ge_1s"] = ch["longest_run"] >= 250
ch["extreme_gt5pct"] = (ch["at_max_frac"] > 0.05) | (ch["at_min_frac"] > 0.05)
ch["near_zero"] = ch["absmax"] < 1e-6
ch["has_nonfinite"] = ch["n"] - ch["n_nan"] - ch["n_inf"] < ch["n"]
summ = ch.groupby("kind").agg(channels=("n", "size"), with_nan=("n_nan", lambda s: int((s > 0).sum())), with_inf=("n_inf", lambda s: int((s > 0).sum())),
                              all_nonfinite=("nonfinite_frac", lambda s: int((s == 1).sum())), flat_full=("flat_full", "sum"),
                              run_ge_1s=("run_ge_1s", "sum"), extreme_gt5pct=("extreme_gt5pct", "sum"), near_zero=("near_zero", "sum"))
print(summ.to_string())
ev_flags = ch.groupby("event").agg(any_nonfinite=("has_nonfinite", "any"), any_flat=("flat_full", "any"), any_run_1s=("run_ge_1s", "any"),
                                   any_extreme=("extreme_gt5pct", "any"), any_near_zero=("near_zero", "any"))
print("\\nevent 단위(어느 채널이든):", ev_flags.sum().to_dict(), "/", len(ev_flags))
ecg_ev = ch[ch.kind == "ECG"].groupby("event").agg(ecg_all_bad=("flat_full", "all"))
print("ECG 전 채널이 flat인 event:", int(ecg_ev["ecg_all_bad"].sum()))
print("\\n신호 종류별 nonfinite 비율>0 인 채널 상위:")
print(ch[ch.nonfinite_frac > 0].sort_values("nonfinite_frac", ascending=False).head(8)[["event", "name", "nonfinite_frac", "n_nan", "n_inf"]].to_string(index=False))
if len(ch):
    lab_ch = ch.merge(lab[["event", "decision_norm"]], on="event")
    print("\\n라벨별 flat/긴 동일값 채널 비율 (해석 주의: 설명용):")
    print(lab_ch.groupby(["kind", "decision_norm"])[["flat_full", "run_ge_1s", "extreme_gt5pct"]].mean().round(4).to_string())
''')

md("""
### 8-1. 헤더 기준 vs 실제 10초 데이터 기준 (유효 채널)
헤더에 신호가 *있다*는 것과 경보 직전 10초에 *쓸 수 있는 값이 있다*는 것은 다르다. 유효 채널 = 10초 구간이 전부 비유한값(NaN/inf)이 아니고 값이 변하는(ptp > 0) 채널.
**이것은 기술용 구분이며 자동 제외 규칙이 아니다.** ECG A/B 규칙·PPG 사용 여부를 정할 때 헤더 기준과 함께 참고한다.
""")
code('''
eff = ch.copy()
eff["effective"] = (eff["nonfinite_frac"] < 1.0) & (eff["ptp"] > 0)
e_ecg = eff[eff.kind == "ECG"].groupby("event")["effective"].sum().rename("ecg_n_effective")
e_ppg = eff[eff.kind == "PPG"].groupby("event")["effective"].sum().rename("ppg_n_effective")
okw = ok.merge(e_ecg, on="event", how="left").merge(e_ppg, on="event", how="left")
okw["ecg_n_effective"] = okw["ecg_n_effective"].fillna(0).astype(int)
okw["ppg_n_effective"] = okw["ppg_n_effective"].fillna(0).astype(int)
okw["ppg_effective"] = okw["ppg_n_effective"] > 0
print("window을 읽은 event:", int(okw.event.isin(ch.event).sum()), "/", len(okw))
print("헤더 ECG 개수 -> 유효 ECG 개수 교차표:")
print(pd.crosstab(okw["ecg_n"], okw["ecg_n_effective"], rownames=["header ECG"], colnames=["effective ECG"]).to_string())
print(f"\\n유효 ECG 0개 {int((okw.ecg_n_effective==0).sum())} | 1개 {int((okw.ecg_n_effective==1).sum())} | 2개 {int((okw.ecg_n_effective==2).sum())} | 3개 이상 {int((okw.ecg_n_effective>=3).sum())}")
print(f"\\nPPG 헤더 제공 {int(okw.has_ppg.sum())} | 10초 구간에서 유효 {int(okw.ppg_effective.sum())} | 헤더 제공이나 무효 {int((okw.has_ppg & ~okw.ppg_effective).sum())}")
g = okw.groupby("split")["ppg_effective"].agg(["sum", "size", "mean"]).round(4); print("\\nPPG 유효 비율(분할별):\\n", g.to_string())
g = okw.groupby("label")["ppg_effective"].agg(["sum", "size", "mean"]).round(4); print("\\nPPG 유효 비율(라벨별):\\n", g.to_string())
yw = (okw["label"] == "TRUE").astype(int)
for nm_, s_ in [("ppg_effective", okw["ppg_effective"].astype(int)), ("ecg_n_effective", okw["ecg_n_effective"])]:
    print(f"AUROC({nm_}) Train/Validation:", [round(auc_binary(s_[(okw.split == sp).values], yw[(okw.split == sp).values]), 4) for sp in ["train", "validation"]])
''')

md("""
## 9. 누수(leakage) 감사
event / record 겹침, 중복, 충돌. **record ID를 patient ID로 가정하지 않는다.** 아래는 공식 분할 파일 자체의 일관성만 확인한다.
""")
code('''
ev_by_split = {s: set(df[df.split == s]["event"]) for s in ["train", "validation", "test"]}
rec_by_split = {s: set(df[df.split == s]["record"]) for s in ["train", "validation", "test"]}
pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
ev_overlap = {f"{a}-{b}": len(ev_by_split[a] & ev_by_split[b]) for a, b in pairs}
rec_overlap = {f"{a}-{b}": len(rec_by_split[a] & rec_by_split[b]) for a, b in pairs}
print("event overlap:", ev_overlap); print("record overlap:", rec_overlap)
print("split 파일 내 중복 event:", int(spl.duplicated("event").sum()), "| event가 둘 이상 split에 있음:", int((spl.groupby("event")["split"].nunique() > 1).sum()))
print("라벨 중복 event rows:", label_audit["duplicate_event_rows"], "| 라벨 충돌:", label_audit["conflict_events"])
per_rec = df.groupby("record").agg(events=("event", "size"), n_true=("is_true", "sum"))
print("record당 event 수 분포:", per_rec["events"].value_counts().sort_index().to_dict())
print("한 record에 True/False가 섞인 record:", int(((per_rec.n_true > 0) & (per_rec.n_true < per_rec.events)).sum()), "/", len(per_rec))
print("※ record 폴더를 환자로 서술한 곳은 데이터셋 페이지뿐이며, 이 감사는 그것을 독립성 증거로 쓰지 않는다. 설계 문서도 동일하게 제한한다.")
''')

md("""
## 10. Raw waveform 시각화 (Train, 경보 직전 10초)
필터링·모델 예측 없음. 표시 순서는 *헤더 순서의 앞 ECG 2개 + PLETH*일 뿐이며 ECG A/B 규칙이 아니다. 예시는 고정 seed로 뽑는다.
""")
code('''
rng = np.random.RandomState(0)
cand = ok[(ok.split == "train") & ok.has_ppg & (ok.ecg_n >= 2)].merge(win[["event", "usable"]], on="event")
cand = cand[cand.usable]
picks = []
for lb in ["TRUE", "FALSE"]:
    sub = cand[cand.label == lb]
    picks += list(sub.iloc[rng.choice(len(sub), size=min(2, len(sub)), replace=False)]["event"])
fig, axes = plt.subplots(len(picks), 3, figsize=(15, 2.6 * len(picks)), squeeze=False)
for i, ev in enumerate(picks):
    row = ok[ok.event == ev].iloc[0]
    sto = int(round(T0_SEC * row.fs)); sfrom = sto - int(round(WIN_SEC * row.fs))
    x = wfdb.rdrecord(str(ANN / row.record / ev), sampfrom=sfrom, sampto=sto, physical=True)
    t = np.arange(x.p_signal.shape[0]) / row.fs - WIN_SEC
    show = list(row.ecg_leads[:2]) + [next(n for n in row.sig_name if kind(n) == "PPG")]
    for j, nm in enumerate(show):
        k = x.sig_name.index(nm)
        axes[i, j].plot(t, x.p_signal[:, k], lw=0.7)
        axes[i, j].set_title(f"{ev} [{row.label}] {nm} ({x.units[k]})", fontsize=8)
        axes[i, j].set_xlabel("time to alarm (s)"); axes[i, j].grid(alpha=.3)
plt.tight_layout(); fig.savefig(OUT / "raw_examples_train.png", dpi=110); plt.show()
print("선택된 event:", picks)
''')

md("## 11. 요약 (VTaC DATA AUDIT SUMMARY)과 저장")
code('''
nm = lambda s: int((ok["ecg_n"] == s).sum())
tr = lambda lb: ok[ok.label == lb]
summary = {
  "dataset_root": str(DATA), "dataset_version": "VTaC v1.1 (physionet download vtac --version 1.1)",
  "labels": label_audit,
  "split": split_table.drop(columns=["match"]).to_dict("records"), "split_match_design": split_table["match"].tolist(),
  "sampling_rate_counts": {int(k): int(v) for k, v in fs_counts.items()},
  "sig_len_counts": {int(k): int(v) for k, v in len_counts.items()},
  "signal_name_events": dict(name_events), "other_names": sorted(n for n in name_events if kind(n) == "other"),
  "ecg_count": {"0": nm(0), "1": nm(1), "2": nm(2), ">=3": int((ok.ecg_n >= 3).sum())},
  "top_ecg_sets": {"|".join(k): int(v) for k, v in ok["ecg_set"].value_counts().head(10).items()},
  "ppg_available": int(ok.has_ppg.sum()), "ppg_unavailable": int((~ok.has_ppg).sum()),
  "ppg_rate_true": round(float(tr("TRUE").has_ppg.mean()), 4), "ppg_rate_false": round(float(tr("FALSE").has_ppg.mean()), 4),
  "ppg_rate_by_split": ok.groupby("split")["has_ppg"].mean().round(4).to_dict(),
  "ecg_effective_count": {"0": int((okw.ecg_n_effective == 0).sum()), "1": int((okw.ecg_n_effective == 1).sum()), "2": int((okw.ecg_n_effective == 2).sum()), ">=3": int((okw.ecg_n_effective >= 3).sum())},
  "ppg_effective": int(okw.ppg_effective.sum()), "ppg_header_but_not_effective": int((okw.has_ppg & ~okw.ppg_effective).sum()),
  "ppg_effective_rate_true": round(float(okw[okw.label == "TRUE"].ppg_effective.mean()), 4), "ppg_effective_rate_false": round(float(okw[okw.label == "FALSE"].ppg_effective.mean()), 4),
  "ppg_effective_rate_by_split": okw.groupby("split")["ppg_effective"].mean().round(4).to_dict(),
  "window10s_usable": int(win.usable.sum()), "window10s_unusable": int((~win.usable).sum()), "window_read_errors": len(win_err),
  "nonfinite_events": int(ev_flags["any_nonfinite"].sum()), "flat_events": int(ev_flags["any_flat"].sum()),
  "run_ge_1s_events": int(ev_flags["any_run_1s"].sum()), "extreme_events": int(ev_flags["any_extreme"].sum()), "near_zero_events": int(ev_flags["any_near_zero"].sum()),
  "header_read_failures": int((hdr["err"] != "").sum()),
  "overlap": {"event": ev_overlap, "record": rec_overlap, "dup_event_rows": label_audit["duplicate_event_rows"], "label_conflicts": label_audit["conflict_events"]},
}
print("[VTaC DATA AUDIT SUMMARY]")
for k in ["dataset_root", "dataset_version"]: print(f"{k}: {summary[k]}")
print("Total labeled events:", label_audit["rows"], "| True VT:", label_audit["true"], "| False VT:", label_audit["false"])
for r in summary["split"]: print(f"  {r['split']}: events {r['events']} (True {r['true']} / False {r['false']}) records {r['records']}")
print("Sampling rate:", summary["sampling_rate_counts"], "| sig_len:", summary["sig_len_counts"])
print("Signal names:", summary["signal_name_events"], "| other:", summary["other_names"])
print("ECG count (header):", summary["ecg_count"]); print("ECG count (effective in 10s window):", summary["ecg_effective_count"]); print("Top ECG combinations:", summary["top_ecg_sets"])
print("PPG effective in 10s window:", summary["ppg_effective"], "| header-present but not effective:", summary["ppg_header_but_not_effective"],
      "| True:", summary["ppg_effective_rate_true"], "| False:", summary["ppg_effective_rate_false"], "| by split:", summary["ppg_effective_rate_by_split"])
print("PPG available/unavailable:", summary["ppg_available"], "/", summary["ppg_unavailable"],
      "| True:", summary["ppg_rate_true"], "| False:", summary["ppg_rate_false"], "| by split:", summary["ppg_rate_by_split"])
print("10s pre-alarm usable/unusable:", summary["window10s_usable"], "/", summary["window10s_unusable"], "| read errors:", summary["window_read_errors"])
print("Events with: non-finite", summary["nonfinite_events"], "| flat", summary["flat_events"], "| >=1s identical run", summary["run_ge_1s_events"],
      "| extreme>5%", summary["extreme_events"], "| near-zero", summary["near_zero_events"])
print("Overlap/dup/conflict:", summary["overlap"])
(OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
hdr.drop(columns=["units", "fmt"], errors="ignore").assign(sig_name=lambda d: d["sig_name"].astype(str)).to_csv(OUT / "header_table.csv", index=False)
win.to_csv(OUT / "window10s_table.csv", index=False); ch.to_csv(OUT / "channel_quality_stats.csv", index=False)
print("saved ->", OUT)
''')

md("""
## 12. 판정 (이 셀은 실행 결과를 본 뒤 `audit_outputs/01_vt_data_audit/01_audit_verdict.md`에 별도 기록한다)
수치로 판단할 항목: 공식 split 사용 가능성 / 경보 직전 10초 / ECG 2유도 규칙 확정 가능성 / PPG 주 입력 사용 가능성 / PPG availability shortcut 위험 / baseline 진행 가능 여부.
**GO / CONDITIONAL GO / STOP**은 위 출력만을 근거로 정하며, 본 노트북에서 모델 학습·baseline·02 Notebook은 만들지 않는다.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, NB_PATH)
print("wrote", NB_PATH, "cells:", len(cells))
