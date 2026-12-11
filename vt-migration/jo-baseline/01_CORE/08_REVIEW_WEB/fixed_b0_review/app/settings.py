"""Explicit inputs and a separate journal for the fixed-B0 team viewer."""
import argparse
from dataclasses import dataclass
from pathlib import Path

from app.storage_guard import checked_folder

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
    workspace_root: Path

    @property
    def binding_path(self) -> Path:
        return self.code_root / "config" / "model_binding.json"


def get_settings() -> Settings:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    return Settings(Path(__file__).resolve().parents[1], args.data_root.resolve(),
                    args.workspace_root.resolve())


def review_directory(settings: Settings) -> Path:
    return checked_folder(settings.code_root / "outputs" / "fixed_b0_journal", settings.data_root)
