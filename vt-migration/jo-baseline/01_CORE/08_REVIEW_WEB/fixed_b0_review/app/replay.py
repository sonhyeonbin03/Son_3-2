"""A local Streamlit v2 component; playback never calls back into Python."""
from pathlib import Path
import numpy as np
import streamlit as st
from app.controller import serializable, digest

ASSETS = Path(__file__).with_name("replay_component")
_core = (ASSETS / "clock.mjs").read_text(encoding="utf-8").replace("export ", "")
_renderer = st.components.v2.component(
    "vt_review_stored_record_replay_130",
    html=(ASSETS / "replay.html").read_text(encoding="utf-8"),
    css=(ASSETS / "replay.css").read_text(encoding="utf-8"),
    js=_core + "\n" + (ASSETS / "replay.js").read_text(encoding="utf-8"),
)


def render(result):
    if result.get("raw") is None:
        st.info("재생할 원본 기록이 없어 재생 기능을 사용할 수 없습니다.")
        for reason in result.get("reasons", []):
            st.caption(str(reason))
        return
    signals = np.asarray(result["raw"], float)
    displayable = np.isfinite(signals).any(axis=1)
    if not displayable.any():
        st.info("재생 가능한 원본 샘플이 없어 재생 기능을 사용할 수 없습니다.")
        for reason in result.get("reasons", []):
            st.caption(str(reason))
        return
    original = result.get("original_mask", result.get("mask", [False]*3))
    payload = serializable({"signals": signals, "displayableMask":displayable, "fs": 250, "duration": 10, "samples": 2500,
                            "mask": result.get("mask", original), "originalMask": original,
                            "labels": ["ECG II", "ECG V", "PPG"], "units": result.get("units", ["", "", ""])})
    identity = digest({"record": result["record"], "event": result["event"], "input": result.get("input_sha256"), "mask": payload["mask"]})[:20]
    _renderer(key="stored_record_" + identity, data=payload, height="content", width="stretch")
