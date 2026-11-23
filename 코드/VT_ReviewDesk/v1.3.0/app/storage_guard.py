"""Check storage location and ownership before any directory or SQLite write."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile

ACTIVE_RELEASE = Path(__file__).resolve().parents[1]
STORAGE_VERSION = "1.3.0"
OWNER = "vt_review_desk"


class StorageProtectionError(ValueError):
    pass


def workspace_root():
    root = next((parent for parent in ACTIVE_RELEASE.parents
                 if (parent / "공통환경" / "shared_python.json").is_file()), None)
    if root is None:
        raise StorageProtectionError("검토 저장 위치를 확인할 개인 프로젝트 루트를 찾지 못했습니다.")
    return root.resolve()


def checked_folder(folder, data_root=None):
    target = Path(folder).resolve()
    workspace = workspace_root()
    own_outputs = ACTIVE_RELEASE / "outputs"
    protected = [Path(data_root).resolve()] if data_root is not None else []
    if os.environ.get("VTAC_DATA_ROOT"):
        protected.append(Path(os.environ["VTAC_DATA_ROOT"]).resolve())
    try:
        shared = json.loads((workspace / "공통환경" / "shared_python.json").read_text(encoding="utf-8-sig"))
        python = Path(shared["python"]).resolve()
        protected.append(python.parent.parent if python.parent.name.lower() == "scripts" else python.parent)
        if shared.get("kernel_config"):
            protected.append(Path(shared["kernel_config"]).resolve().parent)
    except (OSError, ValueError, KeyError) as exc:
        raise StorageProtectionError("공유 환경의 보호 경로를 확인하지 못했습니다.") from exc
    if any(target.is_relative_to(path) for path in protected):
        raise StorageProtectionError("데이터·공유 Python·커널 경로에는 검토 기록을 저장할 수 없습니다.")
    if target.is_relative_to(workspace):
        if not target.is_relative_to(own_outputs):
            raise StorageProtectionError("프로젝트 내부 검토 기록은 이 1.3.0 버전의 outputs 안에만 저장할 수 있습니다.")
    elif not target.is_relative_to(Path(tempfile.gettempdir()).resolve()):
        raise StorageProtectionError("프로젝트 밖의 검토 저장은 시스템 임시 폴더 안에서만 허용됩니다.")
    if target.exists() and not target.is_dir():
        raise StorageProtectionError("검토 저장 위치는 파일이 아닌 폴더여야 합니다.")
    return target


def owner_metadata():
    return {"app_owner": OWNER, "storage_version": STORAGE_VERSION, "owner_code_root": str(ACTIVE_RELEASE)}


def check_existing_journal(path):
    """Inspect a byte copy in memory; never open the existing source DB for writing."""
    source = Path(path).resolve()
    if not source.exists():
        return
    if not source.is_file() or source.stat().st_size == 0:
        raise StorageProtectionError("소유 버전을 확인할 수 없는 기존 DB에는 연결하지 않습니다.")
    if any(Path(str(source) + suffix).exists() for suffix in ("-wal", "-shm")):
        raise StorageProtectionError("기존 DB에 WAL 상태가 있어 소유 버전을 안전하게 확인할 수 없습니다. 별도 임시 폴더를 선택해 주세요.")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(source.read_bytes())
        db.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"calculations", "notes"}.issubset(tables):
            raise StorageProtectionError("현재 검토 기록 형식이 아닌 기존 DB에는 연결하지 않습니다.")
        if "journal_metadata" in tables:
            metadata = dict(db.execute("SELECT key,value FROM journal_metadata"))
            if any(metadata.get(key) != value for key, value in owner_metadata().items()):
                raise StorageProtectionError("다른 앱·코드 위치·버전이 소유한 기존 검토 DB에는 연결하지 않습니다.")
            return
        # Existing 1.3 journals predate ownership metadata; only their own versioned snapshots may be adopted.
        count = 0
        for (payload,) in db.execute("SELECT context_json FROM calculations"):
            context = json.loads(payload)
            if not isinstance(context, dict) or context.get("app_version") != STORAGE_VERSION:
                raise StorageProtectionError("이전 버전 또는 소유 미확인 분석이 있는 DB에는 연결하지 않습니다.")
            count += 1
        if count == 0:
            raise StorageProtectionError("소유 표시와 분석 기록이 없는 기존 DB에는 연결하지 않습니다. 새 임시 폴더를 선택해 주세요.")
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        if isinstance(exc, StorageProtectionError):
            raise
        raise StorageProtectionError("기존 DB의 소유 버전을 읽기 전용으로 확인하지 못했습니다.") from exc
    finally:
        db.close()
