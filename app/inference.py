"""1차 시연 앱용 추론 모듈 (부작용 없음: import해도 Notebook 생성·학습·결과 저장을 하지 않는다).

06~09 Notebook 생성 스크립트(gen_notebook06/07/08/09.py)의 로딩·전처리·모델·품질 함수·잡음 규칙을
그대로 옮겼다. 새 학습·튜닝·Test 사용 없음. 모든 기존 파일은 읽기 전용으로만 연다.
모델 내부 모달리티 순서는 [EMG, IMU, PPG]다.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, welch
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "WSD4FEDSRM"
RES = PROJECT_ROOT / "results"
PILOT_V1 = RES / "trimodal_gate_observation_pilot" / "v1"
PILOT_RUN, PILOT_VERIF = PILOT_V1 / "run", PILOT_V1 / "verification"
QUALITY_DIR = PILOT_V1 / "ppg_quality_gate_pilot"
MANIFEST_PATH = RES / "data_integrity_v2" / "manifest_final_1307" / "window_manifest_final_1307.csv"
PPG_AUDIT_DIR = RES / "ppg_alignment_followup"
APP_RUNS = PROJECT_ROOT / "app_runs"
CKPT_PATH = PILOT_RUN / "G3_best.pt"
CKPT_SHA256_EXPECTED = "a9a18be731cd981086191a779912eae55808113a3c29e3f671c04054fbaae67b"

EMG_FS, IMU_FS, PPG_FS, WIN_SEC = 1000, 100, 200, 10
PPG_WIN = WIN_SEC * PPG_FS
FINAL_BANDPASS_EMG, EMG_ORDER = (20.0, 270.0), 4
PPG_BAND, PPG_ORDER = (0.5, 8.0), 4
CLASS_ORDER = ["Low", "Moderate", "High"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
NUM_CLASSES = 3
MODALITIES = ["EMG", "IMU", "PPG"]          # 모델 내부 순서
DISPLAY_ORDER = ["EMG", "PPG", "IMU"]       # 화면 순서(이름으로 매핑)
GATE_TEMPERATURE, GATE_BETA, GATE_EPS = 1.0, 1.0, 1e-6
Q_MIN, TINY_POWER, QBAND = 0.001, 1e-12, (0.5, 8.0)
PSD = dict(fs=200.0, window="hann", nperseg=512, noverlap=256, detrend=False, scaling="density", average="mean", return_onesided=True)
VARIANTS = {"G3_qPPG": "G3 + PPG 품질 반영 gate (q_PPG_band)", "G3_q1": "G3 (q=1, 품질 미반영)"}
TASK_NAMES = {"task1_35i": "30–40% 내회전(internal rotation)", "task2_45i": "40–50% 내회전(internal rotation)",
              "task3_55i": "50–60% 내회전(internal rotation)", "task4_35e": "30–40% 외회전(external rotation)",
              "task5_45e": "40–50% 외회전(external rotation)", "task6_55e": "50–60% 외회전(external rotation)"}
STATES = ["normal", "noise", "missing"]
EMG_NAMES = ["anterior_deltoid", "infraspinatus", "latissimus_dorsi", "pectoralis_major", "posterior_deltoid", "upper_trapezius"]
IMU_POSITIONS = ["Forearm", "Hand", "Pelvis", "Shoulder", "Sternum", "Upper arm"]
IMU_KINDS = ["acc", "gyr", "mag"]
DEVICE = torch.device("cpu")                # 210개 평가에 충분하고 Jupyter 커널의 GPU 사용과 겹치지 않는다


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _csv(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def imu_channel_labels():
    """54채널 라벨: 위치(알파벳순) x (acc,gyr,mag) x (x,y,z). load_window_imu의 쌓기 순서와 같다."""
    return [f"{p} {k}_{a}" for p in IMU_POSITIONS for k in IMU_KINDS for a in "xyz"]


# ---------------- 전처리 (06과 동일) ----------------
_BP_E = butter(EMG_ORDER, [FINAL_BANDPASS_EMG[0] / (EMG_FS / 2.0), FINAL_BANDPASS_EMG[1] / (EMG_FS / 2.0)], btype="band")
_BP_P = butter(PPG_ORDER, [PPG_BAND[0] / (PPG_FS / 2.0), PPG_BAND[1] / (PPG_FS / 2.0)], btype="band")


def preprocess_emg(raw):
    out = np.empty_like(raw, dtype=np.float32)
    for i in range(raw.shape[0]):
        out[i] = filtfilt(_BP_E[0], _BP_E[1], raw[i] - np.mean(raw[i])).astype(np.float32)
    return out


def preprocess_ppg(raw):
    x = np.asarray(raw, dtype=np.float64)
    x = x - x.mean()
    return filtfilt(_BP_P[0], _BP_P[1], x).astype(np.float32)[None, :]


def apply_norm(arr, st):
    with np.errstate(over="raise", invalid="raise"):
        return ((arr.astype(np.float64) - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32)


# ---------------- 모델 (09와 동일 구조) ----------------
class Conv1DEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(),
                                 nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, embed_dim)

    def forward(self, x):
        return self.proj(self.net(x).squeeze(-1))


class TriModalNet(nn.Module):
    def __init__(self, fusion, emg_ch=6, imu_ch=54, ppg_ch=1, dim=32, temperature=GATE_TEMPERATURE, beta=GATE_BETA, eps=GATE_EPS):
        super().__init__()
        assert fusion in ("uniform", "gate")
        self.fusion, self.dim, self.temperature, self.beta, self.eps = fusion, dim, temperature, beta, eps
        self.emg_encoder = Conv1DEncoder(emg_ch, dim)
        self.imu_encoder = Conv1DEncoder(imu_ch, dim)
        self.ppg_encoder = Conv1DEncoder(ppg_ch, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, NUM_CLASSES))
        if fusion == "gate":
            self.gate_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])

    def embed(self, emg, imu, ppg):
        H = torch.stack([self.emg_encoder(emg), self.imu_encoder(imu), self.ppg_encoder(ppg)], dim=1)
        g = torch.cat([self.gate_heads[i](H[:, i]) for i in range(3)], dim=1).float() if self.fusion == "gate" else torch.zeros(H.shape[0], 3, device=H.device)
        return H, g

    def fuse(self, H, g, avail=None, q=None):
        B = H.shape[0]
        avail = torch.ones(B, 3, dtype=torch.bool, device=H.device) if avail is None else avail.bool()
        q = torch.ones(B, 3, device=H.device) if q is None else q.float().to(H.device)
        any_av = avail.any(dim=1)
        z = g / self.temperature + self.beta * torch.log(torch.clamp(q, min=self.eps))
        keep = avail | (~any_av).unsqueeze(1)
        alpha = torch.softmax(z.masked_fill(~keep, float("-inf")), dim=1) * any_av.unsqueeze(1).float()
        fused = (alpha.unsqueeze(-1) * H.float()).sum(dim=1)
        logits = self.classifier(fused.to(H.dtype))
        logits = torch.where(any_av.unsqueeze(1), logits, torch.zeros_like(logits))
        return logits, alpha, ~any_av


def load_model():
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    m = TriModalNet(ck["kind"])
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.to(DEVICE).eval()


def state_hash(m):
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values() if v.dtype.is_floating_point)).hexdigest()


# ---------------- 품질 대리 점수 (09와 동일) ----------------
def ppg_band_out_ratio(x):
    y = np.asarray(x, dtype=np.float64).ravel().copy()
    if not np.isfinite(y).all():
        return float("nan"), float("nan"), "nonfinite_input"
    y = y - y.mean()
    f, p = welch(y, **PSD)
    nz = f > 0
    total = float(p[nz].sum())
    if not np.isfinite(total):
        return float("nan"), total, "nonfinite_power"
    if total <= TINY_POWER:
        return float("nan"), total, "zero_power"
    inband = (f >= QBAND[0]) & (f <= QBAND[1])
    return float(p[nz & ~inband].sum() / total), total, "ok"


def q_from_r(r, status, r_ref):
    if status == "zero_power":
        return Q_MIN
    if status != "ok" or not np.isfinite(r):
        raise RuntimeError("q 계산 불가 상태: " + status)
    return float(np.clip((1.0 - r) / (1.0 - r_ref), Q_MIN, 1.0))


def quality_batch(X_ppg, r_ref):
    arr = X_ppg.numpy() if torch.is_tensor(X_ppg) else X_ppg
    out = [ppg_band_out_ratio(arr[k]) for k in range(arr.shape[0])]
    return np.array([q_from_r(r, s, r_ref) for r, _, s in out]), np.array([r for r, _, _ in out]), np.array([s for _, _, s in out])


# ---------------- 잡음 (08/09와 동일, 정규화 입력 공간) ----------------
def noise_seed64(window_id, modality, seed):
    return int.from_bytes(hashlib.sha256((str(window_id) + "|" + modality + "|" + str(seed)).encode("utf-8")).digest()[:8], "little")


def noise_one(window_id, modality, seed, shape):
    return np.random.default_rng(noise_seed64(window_id, modality, seed)).standard_normal(shape).astype(np.float32)


# ---------------- 데이터 로딩 (validation 210개, 06과 동일 구간 계산) ----------------
class Context:
    """읽기 전용 컨텍스트: validation 210개의 Clean 정규화 입력, 모델, r_ref."""


def _read_trial_arrays(trial_dir):
    td = DATASET_ROOT / trial_dir
    emg_cols = [_csv(f).iloc[:, 0].to_numpy(dtype=np.float32) for f in sorted((td / "EMG data").glob("*.csv"))]
    imu_cols = []
    for pos_dir in sorted(p for p in (td / "IMU data").iterdir() if p.is_dir()):
        for f in sorted(pos_dir.glob("*.csv")):
            df = _csv(f)
            for col in df.columns:
                imu_cols.append(df[col].to_numpy(dtype=np.float32))
    ppg = _csv(sorted((td / "PPG data").glob("*.csv"))[0]).iloc[:, 0].to_numpy(dtype=np.float64)
    return emg_cols, imu_cols, ppg


def load_context(progress=None):
    assert sha256_file(CKPT_PATH) == CKPT_SHA256_EXPECTED, "checkpoint hash가 인수인계 기록과 다르다"
    saved = _json(PILOT_VERIF / "normalization_stats_and_class_weights_fold0.json")
    stats = {m: {"mean": np.array(saved[m]["mean"], dtype=np.float64), "std": np.array(saved[m]["std"], dtype=np.float64)} for m in MODALITIES}
    manifest = _csv(MANIFEST_PATH)
    trial_tbl = _csv(PPG_AUDIT_DIR / "trial_length_table.csv")
    keyed = manifest.merge(trial_tbl[["subject", "task", "emg_dur_sec", "ppg_rows"]], left_on=["subject_num", "task_order"], right_on=["subject", "task"], how="left", validate="many_to_one")
    keyed["ppg_rows"] = keyed["ppg_rows"].astype(int)
    keyed["o_sec"] = keyed["emg_dur_sec"] - keyed["ppg_rows"] / PPG_FS
    val_ids = _csv(PILOT_VERIF / "window_ids_val_base.csv")[["window_id"]]
    val_df = val_ids.merge(keyed, on="window_id", how="left", validate="one_to_one").sort_values("window_id").reset_index(drop=True)
    assert len(val_df) == 210
    E, I, P = {}, {}, {}
    trials = list(dict.fromkeys(val_df["trial_dir"]))
    for k, td in enumerate(trials):
        emg_cols, imu_cols, ppg = _read_trial_arrays(td)
        for _, r in val_df[val_df["trial_dir"] == td].iterrows():
            e = np.stack([c[r["emg_start"]:r["emg_end"]] for c in emg_cols], axis=0)
            i = np.stack([c[r["imu_start"]:r["imu_end"]] for c in imu_cols], axis=0)
            a = int(np.round((r["t_sec"] - WIN_SEC - r["o_sec"]) * PPG_FS))
            b = a + PPG_WIN
            if a < 0 or b > len(ppg):
                raise RuntimeError("PPG 구간이 파일 밖이다: " + r["window_id"])
            assert e.shape == (6, 10000) and i.shape == (54, 1000), r["window_id"]
            E[r["window_id"]] = apply_norm(preprocess_emg(e), stats["EMG"])
            I[r["window_id"]] = apply_norm(i.astype(np.float32), stats["IMU"])
            P[r["window_id"]] = apply_norm(preprocess_ppg(ppg[a:b]), stats["PPG"])
        if progress:
            progress((k + 1) / len(trials))
    wids = val_df["window_id"].tolist()
    ctx = Context()
    ctx.wids, ctx.val_df = wids, val_df
    ctx.X_CLEAN = {"EMG": torch.from_numpy(np.stack([E[w] for w in wids])), "IMU": torch.from_numpy(np.stack([I[w] for w in wids])),
                   "PPG": torch.from_numpy(np.stack([P[w] for w in wids]))}
    ctx.Y = np.array([LABEL_TO_IDX[l] for l in val_df["label"]], dtype=np.int64)
    ctx.model = load_model()
    ctx.state_hash = state_hash(ctx.model)
    ctx.ckpt_sha256 = CKPT_SHA256_EXPECTED
    ctx.r_ref = float(_json(QUALITY_DIR / "design_config.json")["r_ref"])
    ctx.noise_cache = {}
    return ctx


def noise_for(ctx, modality, seed, idx=None):
    """window별 잡음 배열. idx=None이면 210개 전체(캐시), 아니면 해당 window 하나."""
    shape = tuple(ctx.X_CLEAN[modality].shape[1:])
    if idx is not None:
        return noise_one(ctx.wids[idx], modality, seed, shape)
    k = (modality, seed)
    if k not in ctx.noise_cache:
        ctx.noise_cache[k] = torch.from_numpy(np.stack([noise_one(w, modality, seed, shape) for w in ctx.wids]))
    return ctx.noise_cache[k]


def build_inputs(ctx, states, sigmas, seed, idx=None):
    """상태 설정을 적용한 모델 입력. 원본 텐서는 건드리지 않는다(복사본).
    states: {모달리티: normal|noise|missing}, sigmas: {모달리티: float}
    반환: (X dict, avail (N,3) bool [EMG,IMU,PPG])"""
    sel = slice(None) if idx is None else slice(idx, idx + 1)
    X, avail = {}, []
    for m in MODALITIES:
        x = ctx.X_CLEAN[m][sel].clone()
        s = states[m]
        if s == "noise":
            n = noise_for(ctx, m, seed) if idx is None else torch.from_numpy(noise_for(ctx, m, seed, idx))[None]
            x = x + float(sigmas[m]) * n
        elif s == "missing":
            x = torch.zeros_like(x)
        X[m] = x
        avail.append(s != "missing")
    n_win = X["EMG"].shape[0]
    return X, torch.tensor([avail] * n_win, dtype=torch.bool)


@torch.no_grad()
def run_variants(ctx, X, avail, batch=64):
    """두 변형(G3_q1, G3_qPPG)을 같은 입력에서 계산. 전체 결손이면 softmax·분류를 하지 않고 abstain."""
    n = X["EMG"].shape[0]
    Hs, gs = [], []
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        H, g = ctx.model.embed(X["EMG"][sl], X["IMU"][sl], X["PPG"][sl])
        Hs.append(H.float()); gs.append(g)
    H, g = torch.cat(Hs), torch.cat(gs)
    q_ppg, r, status = quality_batch(X["PPG"], ctx.r_ref)
    ppg_avail = avail[:, 2].numpy()
    q_ppg_report = np.where(ppg_avail, q_ppg, np.nan)       # 결손 PPG의 품질은 N/A
    out = {}
    for name in VARIANTS:
        q = None
        if name == "G3_qPPG":
            q = torch.ones(n, 3)
            q[:, 2] = torch.as_tensor(np.where(ppg_avail, q_ppg, 1.0), dtype=torch.float32)
        logits, alpha, ab = ctx.model.fuse(H, g, avail, q)
        logits = logits.float().cpu().numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        ab = ab.cpu().numpy()
        pred = np.where(ab, -1, logits.argmax(1))
        probs = np.where(ab[:, None], np.nan, probs)
        out[name] = {"pred": pred, "probs": probs, "alpha": alpha.cpu().numpy(), "abstain": ab, "logits": logits}
    out["q_ppg"] = q_ppg_report
    out["r_ppg"] = r
    out["q_status"] = status
    out["gate_logit"] = g.cpu().numpy()
    return out


def metrics(y, pred):
    """분류 지표. 보류(-1)가 있으면 출력된 window만으로 계산하지 않고 coverage와 N/A를 반환한다."""
    ok = pred >= 0
    cov = float(ok.mean())
    if cov < 1.0:
        return {"coverage": cov, "macro_f1": None, "balanced_accuracy": None, "qwk": None, "accuracy": None, "per_class": None, "confusion": None}
    p, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {"coverage": cov, "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=[0, 1, 2])),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "qwk": float(cohen_kappa_score(y, pred, weights="quadratic", labels=[0, 1, 2])),
            "accuracy": float((y == pred).mean()),
            "per_class": [{"class": CLASS_ORDER[i], "precision": float(p[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i in range(3)],
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def clean_results(ctx):
    states = {m: "normal" for m in MODALITIES}
    X, av = build_inputs(ctx, states, {m: 0.0 for m in MODALITIES}, 0)
    return run_variants(ctx, X, av)


def evaluate(ctx, states, sigmas, seed, clean):
    """고정된 설정을 210개 동일 window에 적용. 각 변형을 자신의 Clean 결과와 비교."""
    X, av = build_inputs(ctx, states, sigmas, seed)
    res = run_variants(ctx, X, av)
    summary = {}
    for name in VARIANTS:
        m, mc = metrics(ctx.Y, res[name]["pred"]), metrics(ctx.Y, clean[name]["pred"])
        changed = int((res[name]["pred"] != clean[name]["pred"]).sum())
        row = {"clean": mc, "cond": m, "n_windows": len(ctx.Y), "n_subjects": int(ctx.val_df["subject_num"].nunique()),
               "n_pred_changed": changed, "pred_changed_fraction": changed / len(ctx.Y),
               "mean_alpha": {mod: (float(res[name]["alpha"][:, j].mean()) if m["coverage"] > 0 else None) for j, mod in enumerate(MODALITIES)}}
        if m["macro_f1"] is not None:
            row["drop"] = mc["macro_f1"] - m["macro_f1"]
            row["retention_pct"] = None if mc["macro_f1"] == 0 else m["macro_f1"] / mc["macro_f1"] * 100.0
        else:
            row["drop"] = row["retention_pct"] = None
        if m["coverage"] == 0.0:
            row["pred_changed_fraction"] = None; row["n_pred_changed"] = None
        summary[name] = row
    return res, summary
