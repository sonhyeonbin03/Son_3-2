"""Protect the dedicated fixed-B0 journal and its SQLite file boundary."""
from pathlib import Path
import sqlite3

ACTIVE_RELEASE = Path(__file__).resolve().parents[1]
STORAGE_VERSION = "1.3.0"
OWNER = "vt_team_fixed_b0_review"


class StorageProtectionError(ValueError):
    pass


def checked_folder(folder, data_root=None):
    target = Path(folder).resolve()
    if not target.is_relative_to(ACTIVE_RELEASE / "outputs" / "fixed_b0_journal"):
        raise StorageProtectionError("팀 고정 B0의 전용 outputs 경로에만 검토 기록을 저장할 수 있습니다.")
    if data_root is not None:
        data = Path(data_root).resolve()
        if target.is_relative_to(data) or data.is_relative_to(target):
            raise StorageProtectionError("데이터 폴더와 겹치지 않는 검토 저장 경로가 필요합니다.")
    if target.exists() and not target.is_dir():
        raise StorageProtectionError("검토 저장 위치는 폴더여야 합니다.")
    return target


def owner_metadata():
    return {"app_owner": OWNER, "storage_version": STORAGE_VERSION, "owner_code_root": str(ACTIVE_RELEASE)}


def check_existing_journal(path):
    """Check ownership and schema without opening an existing database for writing."""
    source = Path(path)
    sidecars = [source.with_name(source.name + suffix) for suffix in ("-wal", "-shm", "-journal")]
    if source.is_symlink() or any(sidecar.exists() or sidecar.is_symlink() for sidecar in sidecars):
        raise StorageProtectionError("검토 DB 연결을 종료하고 기존 파일과 SQLite 복구 상태를 확인해 주세요.")
    if not source.exists():
        return
    if not source.is_file() or not source.stat().st_size:
        raise StorageProtectionError("검토 DB의 파일 형식과 소유 상태를 확인할 수 없습니다.")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(source.read_bytes())
        db.execute("PRAGMA query_only=ON")
        schemas = {
            "calculations": (
                {"calculation_id", "record_id", "event_id", "created_utc", "signature", "context_json"},
                "calculation_id",
            ),
            "notes": (
                {"revision_id", "record_id", "event_id", "created_utc", "status", "assessment", "note", "calculation_id"},
                "revision_id",
            ),
            "journal_metadata": ({"key", "value"}, "key"),
        }
        for table, (expected_fields, expected_key) in schemas.items():
            columns = db.execute("SELECT name, pk FROM pragma_table_info(?)", (table,)).fetchall()
            fields = {name for name, _ in columns}
            primary_key = [(name, position) for name, position in columns if position]
            if fields != expected_fields or primary_key != [(expected_key, 1)]:
                raise StorageProtectionError("팀 고정 B0 검토 DB 형식과 일치하지 않습니다.")
        metadata_rows = db.execute("SELECT key,value FROM journal_metadata").fetchall()
        metadata = dict(metadata_rows)
        if len(metadata_rows) != len(metadata):
            raise StorageProtectionError("기존 검토 DB의 소유 정보 키가 중복되었습니다.")
        if any(metadata.get(key) != value for key, value in owner_metadata().items()):
            raise StorageProtectionError("기존 DB의 앱·코드 위치·버전이 현재 검토 화면과 다릅니다.")
    except (sqlite3.Error, OSError) as exc:
        raise StorageProtectionError("기존 검토 DB의 형식과 소유 상태를 확인하지 못했습니다.") from exc
    finally:
        db.close()
