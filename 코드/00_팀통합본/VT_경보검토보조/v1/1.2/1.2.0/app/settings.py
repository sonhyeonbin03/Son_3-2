"""Workspace discovery without creating a Python environment or copying source data."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import sleep
from uuid import uuid4

VERSION = "1.2.0"
CHANNELS = ("II", "V", "PLETH")
CHANNEL_LABELS = ("ECG II", "ECG V", "PPG")
STATES = {"alarm_support": "VT 경보 지지", "suspected_false_alarm": "오경보 의심", "defer": "판단 보류"}
STATUSES = ("미검토", "검토 중", "검토 완료")
ASSESSMENTS = ("아직 선택하지 않음", "VT 경보로 보임", "오경보로 의심", "판단하기 어려움")


@dataclass(frozen=True)
class Settings:
    code_root: Path
    data_root: Path
    model_run: str | None = None
    state_override: Path | None = None


def get_settings():
    code = Path(__file__).resolve().parents[1]
    workspace = next((parent for parent in code.parents if (parent / "공통환경" / "shared_python.json").is_file()), None)
    if workspace is None:
        raise RuntimeError("공유 환경 기록이 있는 프로젝트 폴더를 찾지 못했습니다.")
    return Settings(code, Path(os.environ.get("VTAC_DATA_ROOT", workspace / "데이터셋" / "VTaC" / "1.1")),
                    os.environ.get("VT_REVIEW_RUN_DIR"),
                    Path(os.environ["VT_DESK_OUTPUT_DIR"]) if os.environ.get("VT_DESK_OUTPUT_DIR") else None)


def review_directory(settings):
    """A stable pointer reconnects the version-specific, uniquely named review output."""
    if settings.state_override is not None:
        settings.state_override.mkdir(parents=True, exist_ok=True)
        return settings.state_override
    outputs = settings.code_root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    pointer = outputs / "review_desk_workspace.json"
    if not pointer.exists():
        name = "ui_desk_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
        folder = outputs / name
        folder.mkdir()
        try:
            with pointer.open("x", encoding="utf-8") as target:
                json.dump({"folder": name, "version": VERSION}, target)
        except FileExistsError:
            pass
    for attempt in range(5):
        try:
            name = json.loads(pointer.read_text(encoding="utf-8"))["folder"]
            break
        except json.JSONDecodeError:
            if attempt == 4:
                raise RuntimeError("검토 작업공간 기록을 읽지 못했습니다.")
            sleep(0.02)
    folder = (outputs / name).resolve()
    if folder.parent != outputs.resolve() or not folder.name.startswith("ui_desk_"):
        raise ValueError("검토 작업공간이 이 코드 버전의 출력 폴더 밖을 가리킵니다.")
    folder.mkdir(exist_ok=True)
    return folder
