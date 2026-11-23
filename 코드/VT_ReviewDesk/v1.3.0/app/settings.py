"""Workspace discovery without creating a Python environment or copying source data."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import sleep
from uuid import uuid4
from app.storage_guard import checked_folder, check_existing_journal

VERSION = "1.3.0"
MODEL_TRAINING_VERSION = "1.2.0"
CHANNELS = ("II", "V", "PLETH")
CHANNEL_LABELS = ("ECG II", "ECG V", "PPG")
STATES = {"alarm_support": "VT 경보 지지", "suspected_false_alarm": "오경보 의심", "defer": "판단 보류"}
STATUSES = ("미검토", "검토 중", "검토 완료")
ASSESSMENTS = ("아직 선택하지 않음", "VT 경보로 보임", "오경보로 의심", "판단하기 어려움")


@dataclass(frozen=True)
class Settings:
    code_root: Path
    data_root: Path
    binding_path: str | None = None
    state_override: Path | None = None


def get_settings():
    code = Path(__file__).resolve().parents[1]
    workspace = next((parent for parent in code.parents if (parent / "공통환경" / "shared_python.json").is_file()), None)
    if workspace is None:
        raise RuntimeError("공유 환경 기록이 있는 프로젝트 폴더를 찾지 못했습니다.")
    return Settings(code, Path(os.environ.get("VTAC_DATA_ROOT", workspace / "데이터셋" / "VTaC" / "1.1")),
                    os.environ.get("VT_DESK_BINDING_PATH"),
                    Path(os.environ["VT_DESK_OUTPUT_DIR"]) if os.environ.get("VT_DESK_OUTPUT_DIR") else None)


def review_directory(settings):
    """A stable pointer reconnects the version-specific, uniquely named review output."""
    if settings.state_override is not None:
        target = checked_folder(settings.state_override, settings.data_root)
        check_existing_journal(target / "review_desk.sqlite3")
        target.mkdir(parents=True, exist_ok=True)
        return target
    outputs = checked_folder(settings.code_root / "outputs", settings.data_root)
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
            connection = json.loads(pointer.read_text(encoding="utf-8"))
            if connection.get("version") != VERSION:
                raise ValueError("검토 작업공간 연결 기록의 버전이 현재 화면과 다릅니다.")
            name = connection["folder"]
            break
        except json.JSONDecodeError:
            if attempt == 4:
                raise RuntimeError("검토 작업공간 기록을 읽지 못했습니다.")
            sleep(0.02)
    folder = (outputs / name).resolve()
    if folder.parent != outputs.resolve() or not folder.name.startswith("ui_desk_"):
        raise ValueError("검토 작업공간이 이 코드 버전의 출력 폴더 밖을 가리킵니다.")
    checked_folder(folder, settings.data_root)
    check_existing_journal(folder / "review_desk.sqlite3")
    folder.mkdir(exist_ok=True)
    return folder
