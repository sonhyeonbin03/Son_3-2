"""Optional development review using the pinned VT Review Desk B0 runtime."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

CODE_ROOT = Path(__file__).resolve().parent
BASELINE_WEB_ROOT = CODE_ROOT.parent
for directory in (BASELINE_WEB_ROOT, CODE_ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from vtac_review.development_catalog import DataContractError, load_development_catalog

CHANNEL_NAMES = ("ECG II", "ECG V", "PPG")
STATE_LABELS = {
    "alarm_support": "VT 경보 지지",
    "suspected_false_alarm": "오경보 의심",
    "defer": "판단 보류",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    st.set_page_config(page_title="VT Review Desk · 고정 B0", layout="wide")
    st.title("VT Review Desk · 고정 B0")
    st.caption("연구용 사후 검토 · VTaC 1.1 train/val · ECG II, ECG V, PPG")
    try:
        entries, summary = load_development_catalog(args.data_root)
    except (DataContractError, OSError, UnicodeError) as exc:
        st.error(f"공식 검토 목록을 읽지 못했습니다: {exc}")
        return

    counts = summary["split_counts"]
    splits = [split for split in ("train", "val") if counts.get(split)]
    if not splits:
        st.info("검토 가능한 train/val 경보가 없습니다.")
        return

    split = st.selectbox("데이터 분할", splits)
    events = [(row["record"], row["event"]) for row in entries if row["split"] == split]
    record, event = st.selectbox(
        "경보 기록",
        events,
        format_func=lambda value: f"{value[0]} / {value[1]}",
    )
    st.caption(f"선택한 분할의 검토 가능 경보 {len(events):,}건")

    if not st.button("고정 B0로 분석", type="primary"):
        return

    try:
        from vt_review.binding import ModelBindingError, open_bound_runtime
    except ImportError as exc:
        st.error(f"고정 B0 실행 환경에 필요한 모듈을 불러오지 못했습니다: {exc}")
        return

    try:
        runtime, binding = open_bound_runtime(
            CODE_ROOT / "config" / "model_binding.json",
            code_root=CODE_ROOT,
            data_root=args.data_root,
            workspace_root=args.workspace_root,
        )
        bound_metadata = binding.manifest["dataset_summary"]["metadata"]["metadata_sha256"]
        if any(bound_metadata.get(name) != digest for name, digest in summary["metadata_sha256"].items()):
            st.error("검토 목록의 메타데이터와 고정 실행 기록의 메타데이터가 다릅니다.")
            return
        result = runtime.analyze_event(record, event)
    except (ModelBindingError, OSError, ValueError) as exc:
        st.error(f"고정 B0를 연결하거나 분석하지 못했습니다: {exc}")
        return

    state = STATE_LABELS[result["state"]]
    score = result["score"]
    score_label = f"{score:.4f}" if score is not None else "판단 보류"
    provenance = binding.provenance
    score_column, threshold_column = st.columns(2)
    score_column.metric("모델 점수", score_label)
    threshold_column.metric("고정 임계값", f"{result['threshold']:.4f}")
    st.write(f"모델 결과: {state} · {record} / {event} · {split}")
    st.caption(f"고정 실행: {provenance['run_id']}")
    for reason in result["reasons"]:
        st.write(reason)
    with st.expander("분석 근거"):
        st.json({
            "record": result["record"],
            "event": result["event"],
            "split": result["split"],
            "run_id": provenance["run_id"],
            "binding_sha256": provenance["binding_sha256"],
            "checkpoint_sha256": result["checkpoint_hash"],
            "preprocessing_hash": result["preprocessing_hash"],
            "model_selection_policy": provenance["selection_policy"],
            "threshold": result["threshold"],
            "input_sha256": result.get("input_sha256"),
            "metadata_sha256": summary["metadata_sha256"],
        })

    # Each series gets its own axis because ECG and PPG have different units.
    if not result.get("load_error"):
        for i, label in enumerate(CHANNEL_NAMES):
            if not result["mask"][i]:
                st.caption(f"{label} · 사용 불가")
                continue
            unit = result["units"][i]
            column = f"{label} ({unit})" if unit else label
            series = pd.DataFrame(
                {column: result["raw"][i]},
                index=pd.Index(result["time"] - 300, name="경보 시점 기준 시간 (초)"),
            )
            st.line_chart(series, y=column)


if __name__ == "__main__":
    main()
