<div align="center">

<img src="assets/banner.svg" alt="VT Alarm ReviewDesk" width="100%">

# 🫀 VT Alarm ReviewDesk

**Re-open the alarm, compare the inputs, keep the reasoning.**

A post-hoc review prototype for ICU ventricular tachycardia (VT) alarms that shows ECG·PPG waveforms together with a fixed CNN's input-dependent responses.

[한국어 README](README.md)

<img src="assets/screenshots/waveform-replay-0060de_0560.gif" alt="10-second ECG II, ECG V and PPG before a VT alarm" width="800">

<sub>Validation alarm <code>0060de_0560</code>, model input window (−10 to 0 s relative to the alarm). Raw VTaC 1.1 data with display band-pass filters only; not an app recording or model output.</sub>

</div>

> [!WARNING]
> A course design prototype for **post-hoc review only**. Scores are not calibrated clinical probabilities. In the 2026-11-24 fixed-B0 primary result the model labelled **29 of 137 true VT alarms as "suspected false alarm"**. Do not use it for diagnosis, treatment, real-time alarm control or automatic alarm silencing.

## Why

- In a 31-day study of five ICUs (461 adults) at UCSF, monitors produced 2,558,760 alarms, and **88.8% of 12,671 annotated arrhythmia alarms were false** ([Drew et al., PLoS One 2014](https://doi.org/10.1371/journal.pone.0110274)).
- A single AI score does not tell the reviewer *which signal* it relies on, *how fragile* it is to noisy segments, or *what the conditions were* when a decision was made.

## What it does

| Feature | Description |
|---|---|
| Waveforms & availability | Synchronised ECG II, ECG V and PPG for the 10 s before the alarm, with per-channel availability flags |
| Fixed B0 score | Same weights, preprocessing and threshold every time; abstains when no ECG is available |
| Input-combination comparison | All 8 channel subsets: 6 scored (ECG present), 2 abstained with a reason |
| Time-segment influence | 1 s windows, 0.5 s stride, replaced by a baseline; shows `Δscore = original − replaced` |
| Recorded-waveform replay | One shared clock for three channels, 0.25–4× speed, keyboard control |
| Review history | Reviewer status, judgement and notes stored with the input subset, influence map and model/input hashes (SQLite, JSON export) |

Example: for validation alarm `0060de_0560`, the full-input score is 0.8887 (supports VT) but drops to 0.5809 (suspected false alarm) when ECG II is removed — the reviewer can see that the decision leans on ECG II.

<img src="assets/diagrams/input-exclusion-example.png" alt="Score change when ECG II is excluded" width="640">

### Actual app demonstration

<img src="assets/screenshots/app-demo-0060de_0560.gif" alt="Edited ReviewDesk 1.3.0 app screenshots: full-input score 0.8887, existing combination table showing 0.5809 with ECG II excluded, and recorded-waveform seek views" width="820">

**Edited demonstration assembled from real ReviewDesk 1.3.0 screenshots; not a continuous screen recording.** Only validation alarm `0060de_0560` is shown: the full-input score (0.8887), the existing input-combination table (0.5809 with ECG II excluded), then seek views from −10 to 0 s before the alarm. No input-selection action is demonstrated.

The model result is computed once for the whole 10-second input window and stays fixed while the replay cursor moves; seeking does not trigger new inference. The edited timing does not measure app latency or continuous playback performance, and the demonstration provides no evidence of clinical effectiveness. Header and footer annotations were added during editing. The interface and in-image annotations are in Korean. [Capture conditions and limitations](assets/screenshots/app-demo-0060de_0560.manifest.json).

## Data & model

| Item | Value |
|---|---|
| Dataset | [VTaC 1.1](https://physionet.org/content/vtac/1.1/), PhysioNet, CC BY-SA 4.0 — 5,037 annotated alarms, 2,260 records |
| Split | Official record-level split: train 4,060 / val 495 / test 482 alarms |
| Input | `[290, 300)` s, 250 Hz, `[3, 2500]`; ECG 0.5–40 Hz + train z-score, PPG 0.5–8 Hz + median/MAD |
| Model | ReviewFusionCNN B0, 5,978 parameters: shared ECG encoder, separate PPG encoder, masked softmax gate fusion |
| Selection | Seed 2027, epoch 18 by val AP; threshold 0.6511 by val F1. Single model, not an ensemble |

## Results (2026-11-24 fixed-B0 evaluation batch, primary model)

| AUROC | AP | Sensitivity | Specificity | Precision | F1 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.9289 | 0.8388 | 78.83% | 89.77% | 75.52% | 0.7714 |

TP/TN/FP/FN = 108/307/35/29 on 479 scored alarms; 3 abstained (no ECG). The same test set was re-evaluated later during development, so it is no longer treated as an untouched final test.

## Reproduce in one minute (clone only)

The repository ships the fixed B0 weights (seed 2027, 40 KB) and one validation alarm (`0060de_0560`, original VTaC WFDB files, official SHA256). No other download is needed.

Tested on Python 3.11–3.13 (CI: Ubuntu 3.11/3.12/3.13, Windows 3.12).

```bash
git clone https://github.com/sonhyeonbin03/Son_3-2.git
cd Son_3-2
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python demo/run_demo.py   # full score 0.8887 (VT alarm supported); without ECG II 0.5809 (suspected false alarm)
streamlit run demo/app_demo.py   # simplified review screen on the same sample
python demo/verify_val_metrics.py   # recompute threshold 0.6511, val AP/AUROC from 495 val predictions
python -m pytest tests    # 41 automated checks
```

The demo refuses to run if the weight or preprocessing hash differs from `model_binding.json`, and fails unless the score and gate weights (training-time validation record) and the ECG-II-excluded score (app 1.3.0 verification export, 2026-11-23) match within an absolute tolerance of 1e-5. GitHub Actions runs both on Ubuntu and Windows for every commit. This reproduces one case's behaviour, not the reported performance.

## Verification

- 10,074 annotated waveform files checked by SHA256; zero record overlap between splits
- App 1.3.0 matches 1.2.0 on all 495 validation alarms; 27 UI/storage regression checks passed; 65 independent release-package checks completed on 2026-11-24
- The model is bound by explicit weight and preprocessing hashes; it refuses to run on mismatch

## Team

Konyang University, Department of Medical IT Engineering — 3rd-year design project.
Students: 손현빈 Son Hyeonbin ([@sonhyeonbin03](https://github.com/sonhyeonbin03)) · 홍성우 ([@ghdtjddn0304-sketch](https://github.com/ghdtjddn0304-sketch)) · 조민수 ([@minsiiiu](https://github.com/minsiiiu)). Development was supported by two AI teams (Claude and GPT) that cross-review each other's work; scope and publication decisions are made by the human team.

| Member | Code contribution | Design deliverables |
|---|---|---|
| 손현빈 | Fixed-B0 binding and final integration (#9, #11), public release (#16–#20) | Requirements analysis, detailed design, integration test report, completion report, topic proposal, logo selection |
| 홍성우 | Entry point and run-mode separation (#8, #10) | Development plan, requirements review, high-level design, configuration management plan, source code document, meeting minutes |
| 조민수 | Baseline research code (#6), review-DB protection (#7) | Risk plan, quality plan, unit test plan and report, integration test plan |

Commits by the `claude` account are documentation, CI and demo work written by an AI tool (Claude) at 손현빈's request.

## Design deliverables

The 16 course deliverables (Korean, HWPX) are in [`산출물/`](산출물/README.md), grouped by stage: proposal, plan, analysis, design, implementation, test, completion. The seven meeting records (Sep 8 – Dec 8, 2026) are in [`산출물/08_회의록`](산출물/08_회의록/README.md).

## Citation & license

See [CITATION.cff](CITATION.cff). Please also cite the VTaC paper: Lehman L. et al., *VTaC: A Benchmark Dataset of Ventricular Tachycardia Alarms from ICU Monitors*, NeurIPS 2023 Datasets and Benchmarks Track.
Source code (`vt-migration/`, `demo/run_demo.py`, `tests/`, `.github/`) is released under the [MIT License](LICENSE-CODE). Documentation and figures are released under [CC BY-SA 4.0](LICENSE). The bundled weights and validation sample in `demo/` are derived from VTaC 1.1 and remain under CC BY-SA 4.0.
