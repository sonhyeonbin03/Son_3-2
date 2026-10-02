import numpy as np, pandas as pd
from pathlib import Path
root = Path(r"D:\홍성우\설계\3-2설계\WSD4FEDSRM\EMG, IMU, and PPG data")
rows = []
for f in sorted(root.rglob("*.csv")):
    if "IMU data" not in f.parts:
        continue
    df = pd.read_csv(f, encoding="utf-8-sig")
    a = df.to_numpy(dtype=np.float64)
    m = np.abs(a).max(axis=0)
    for j, c in enumerate(df.columns):
        rows.append((f.parts[-5 if False else -5], f.parts[-4] if False else str(f.relative_to(root)), c, len(df), float(m[j]), int((np.abs(a[:, j]) > 1e3).sum())))
d = pd.DataFrame(rows, columns=["x", "file", "col", "n", "max_abs", "n_gt_1e3"])
d = d.drop(columns=["x"])
print("IMU 파일-컬럼 수:", len(d), "| max_abs 전체 최대:", d.max_abs.max())
print("max_abs > 1e3 인 (파일,컬럼):")
print(d[d.max_abs > 1e3].sort_values("max_abs", ascending=False).to_string())
# S27 task1 sternum acc 상세
p = root / "30-40_ internal rotation" / "Subject 27" / "IMU data" / "Sternum" / "acc_sternum.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
print(list(df.columns), len(df))
for c in df.columns:
    v = df[c].to_numpy(dtype=np.float64)
    idx = np.where(np.abs(v) > 1e3)[0]
    print(c, "n>1e3:", len(idx), "idx range:", (int(idx.min()), int(idx.max())) if len(idx) else None, "max:", float(np.abs(v).max()), "median abs:", float(np.median(np.abs(v))))
