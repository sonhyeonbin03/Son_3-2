# S27|task1_35i|t060 IMU 결함 후보의 상세 근거 확인 (읽기 전용, manifest/결과 미변경, 학습 없음)
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"D:\홍성우\설계\3-2설계")
DS = ROOT / "WSD4FEDSRM" / "EMG, IMU, and PPG data"
TRIAL = DS / "30-40_ internal rotation" / "Subject 27"
V2 = ROOT / "results" / "data_integrity_v2"
F = TRIAL / "IMU data" / "Sternum" / "acc_sternum.csv"

print("[1] 파일:", F, "| exists:", F.exists(), "| bytes:", F.stat().st_size)
raw = F.read_bytes()
lines = raw.split(b"\n")
print("    첫 줄(헤더) raw:", lines[0])
print("    총 줄 수(빈 줄 포함):", len(lines), "| BOM:", raw[:3] == b"\xef\xbb\xbf")
IDX = (5090, 5091)
print("[2] raw 텍스트 (data index i는 파일의 i+2번째 줄; 헤더가 1번째 줄)")
for i in range(5087, 5095):
    print("    idx", i, "line", i + 2, "raw:", lines[i + 1])
df = pd.read_csv(F, encoding="utf-8-sig")
print("    pandas dtypes:", dict(df.dtypes.astype(str)), "| shape:", df.shape)
for i in IDX:
    txt = lines[i + 1].decode().strip().split(",")
    print("    idx", i, "텍스트 필드:", txt, "-> float64 parse:", [float(t) for t in txt], "| pandas:", df.iloc[i].tolist())
    assert [float(t) for t in txt] == df.iloc[i].tolist()
# 텍스트 필드에 비표준 문자가 없는지
bad = 0
for ln in lines[1:]:
    s = ln.strip()
    if not s:
        continue
    parts = s.split(b",")
    if len(parts) != 3:
        bad += 1
        continue
    try:
        [float(p) for p in parts]
    except ValueError:
        bad += 1
print("    파일 전체에서 필드 수가 3이 아니거나 float 변환이 안 되는 줄 수:", bad, "| NaN:", int(df.isna().sum().sum()))

a = df.to_numpy(dtype=np.float64)
print("[3] sample 수/index/시각")
for j, c in enumerate(df.columns):
    idx = np.where(np.abs(a[:, j]) > 1e3)[0]
    print("    ", c, "| |x|>1e3:", len(idx), "| idx:", idx.tolist(), "| trial 상대시각(s, 100Hz, idx/100):", (idx / 100).tolist(), "| 최대 |x|:", float(np.abs(a[:, j]).max()))
print("    파일 길이:", len(df), "samples =", len(df) / 100, "s")

print("[4] 주변 정상 구간")
mask = np.ones(len(a), bool); mask[list(IDX)] = False
for name, sl in [("직전 50 sample(5040~5089)", slice(5040, 5090)), ("직후 50 sample(5092~5141)", slice(5092, 5142)), ("window[5000,6000) 결함 2 sample 제외", None), ("파일 전체 결함 2 sample 제외", None)]:
    for j, c in enumerate(df.columns):
        if name.startswith("window"):
            v = np.delete(a[5000:6000, j], [90, 91])
        elif name.startswith("파일"):
            v = a[mask, j]
        else:
            v = a[sl, j]
        print("    ", name, c, "min/max/median/std:", round(float(v.min()), 3), round(float(v.max()), 3), round(float(np.median(v)), 3), round(float(v.std()), 3))
print("    결함 sample 전후 값(idx 5089~5092):")
print(df.iloc[5089:5093].to_string())
print("    결함 sample의 가속도 벡터 크기(m/s^2):", [float(np.linalg.norm(a[i])) for i in IDX], "| g 환산(/9.80665):", [float(np.linalg.norm(a[i]) / 9.80665) for i in IDX])
print("    인접 sample 간 차이(|Δ|) 최대, 결함 제외 파일 전체(m/s^2/sample):", [float(np.abs(np.diff(a[mask, j])).max()) for j in range(3)])

print("[5] 같은 시각(idx 5085~5095)의 다른 센서 값 (같은 trial)")
for p in sorted((TRIAL / "IMU data").iterdir()):
    for f in sorted(p.glob("*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        seg = d.iloc[5088:5094].to_numpy(dtype=np.float64)
        print("    ", p.name + "/" + f.name, "| len", len(d), "| 5088~5093 구간 최대|x|:", round(float(np.abs(seg).max()), 3), "| 파일 전체 최대|x|:", round(float(np.abs(d.to_numpy(dtype=np.float64)).max()), 3), "| 열:", list(d.columns))
for f in sorted((TRIAL / "EMG data").glob("*.csv")):
    d = pd.read_csv(f, encoding="utf-8-sig")
    seg = d.iloc[50880:50930, 0].to_numpy(dtype=np.float64)
    print("    EMG", f.stem, "| 50.88~50.93 s 구간 최대|x|(mV):", round(float(np.abs(seg).max()), 4))

print("[6] 데이터셋 전체 acc 열의 최대|x| 분포 (해당 3열 제외; 참고용, 임계값으로 사용하지 않음)")
mx = []
for f in sorted(DS.rglob("acc_*.csv")):
    d = pd.read_csv(f, encoding="utf-8-sig").to_numpy(dtype=np.float64)
    m = np.abs(d).max(axis=0)
    if f == F:
        continue
    mx.extend(m.tolist())
mx = np.array(mx)
print("    acc 열 수(해당 파일 제외):", len(mx), "| 열별 최대|x|의 중앙값/95%/99.9%/최대:", [round(float(x), 2) for x in (np.median(mx), np.percentile(mx, 95), np.percentile(mx, 99.9), mx.max())])

print("[7] 영향받는 window (기존 window 구간 정의 [t-10,t) IMU 100Hz)")
man = pd.read_csv(V2 / "manifest" / "window_manifest_before_1309.csv", encoding="utf-8-sig")
sub = man[(man.subject_num == 27) & (man.task_order == "task1_35i")]
hit = sub[(sub.imu_start <= 5091) & (sub.imu_end > 5090)]
print("    S27/task1_35i window 수:", len(sub), "| t_sec:", sub.t_sec.tolist())
print("    idx 5090~5091을 포함하는 window:", hit[["window_id", "label", "rpe_value", "imu_start", "imu_end"]].to_dict("records"))
print("    (5090과 5091은 모두 t=60 window의 [5000,6000) 안에 있음; 다른 window와 겹치지 않음)")
print("    다른 subject/trial에서 같은 파일 경로를 쓰는 window: 없음(파일은 trial 단위)")
allmax = pd.read_csv(V2 / "verification" / "window_raw_range_corrected.csv", encoding="utf-8-sig")
print("    1308 window 중 raw_imu_max_abs > 1e3인 window:", allmax[allmax.raw_imu_max_abs > 1e3].to_dict("records"))
print("    1308 window 중 raw_emg_max_abs 최대:", float(allmax.raw_emg_max_abs.max()))
w1308 = pd.read_csv(V2 / "manifest" / "window_manifest_corrected_1308.csv", encoding="utf-8-sig")
print("    (참고) 두 번째로 큰 raw_imu_max_abs window:", allmax.sort_values("raw_imu_max_abs", ascending=False).iloc[1].to_dict())

print("[8] Subject 27 fold별 역할")
asg = json.load(open(V2 / "verification" / "fold_subject_assignment.json", encoding="utf-8"))
for f in asg["folds"]:
    role = "TRAIN" if 27 in f["train_subjects"] else ("VAL" if 27 in f["val_subjects"] else "TEST")
    print("    fold_0based", f["fold"], "= fold_1based", f["fold"] + 1, "->", role)

print("[9] fold_0based=0(=1-based 1, S27=TRAIN) Sternum acc 통계: 결함 window 포함/제외 (진단용, manifest 미변경)")
tr = set(asg["folds"][0]["train_subjects"])
w = w1308[w1308.subject_num.isin(tr)].copy()
cols = df.columns.tolist()
def stats(ws):
    s = np.zeros(3); n = 0; ss = np.zeros(3)
    cache = {}
    data = []
    for _, r in ws.iterrows():
        td = ROOT / "WSD4FEDSRM" / r.trial_dir
        key = str(td)
        if key not in cache:
            cache[key] = pd.read_csv(td / "IMU data" / "Sternum" / "acc_sternum.csv", encoding="utf-8-sig").to_numpy(dtype=np.float32)
        data.append(cache[key][int(r.imu_start):int(r.imu_end)].T.astype(np.float32))
    for x in data:
        s += x.astype(np.float64).sum(axis=1); n += x.shape[1]
    mean = s / n
    for x in data:
        d_ = x.astype(np.float64) - mean[:, None]; ss += (d_ * d_).sum(axis=1)
    return mean, np.sqrt(ss / n), len(data)
m_with, s_with, n_with = stats(w)
m_wo, s_wo, n_wo = stats(w[w.window_id != "S27|task1_35i|t060"])
saved = json.load(open(V2 / "verification" / "normalization_stats_fold0.json", encoding="utf-8"))
ix = [saved["imu_channels"].index("Sternum/" + c) for c in cols]
print("    저장된 fold0 통계(04b 검증에서 계산, 결함 window 포함): mean", [round(saved["imu_mean"][i], 4) for i in ix], "std", [round(saved["imu_std"][i], 4) for i in ix])
print("    이번 재계산(포함, n=%d):" % n_with, "mean", np.round(m_with, 4).tolist(), "std", np.round(s_with, 4).tolist(), "| 저장값과 일치:", bool(np.allclose(s_with, [saved["imu_std"][i] for i in ix], rtol=1e-9) and np.allclose(m_with, [saved["imu_mean"][i] for i in ix], rtol=1e-9, atol=1e-12)))
print("    진단용 재계산(t060 제외, n=%d):" % n_wo, "mean", np.round(m_wo, 4).tolist(), "std", np.round(s_wo, 4).tolist())
print("    std 비율(포함/제외):", np.round(s_with / s_wo, 1).tolist())
print("    다른 fold(S27이 train에 없음)의 저장된 std:")
for k in range(1, 5):
    s = json.load(open(V2 / "verification" / ("normalization_stats_fold" + str(k) + ".json"), encoding="utf-8"))
    print("     fold_0based", k, [round(s["imu_std"][s["imu_channels"].index("Sternum/" + c)], 4) for c in cols])
x = a[5090]
print("    결함 sample의 z (포함 통계):", np.round((x - m_with) / s_with, 1).tolist(), "| (제외 통계):", np.round((x - m_wo) / s_wo, 1).tolist())
print("    fold0에서 영향받는 범위: 이 3개 채널(전체 54개 IMU 채널 중)의 정규화 척도가 모든 window에 적용됨(train/val/test 공통 통계)")
