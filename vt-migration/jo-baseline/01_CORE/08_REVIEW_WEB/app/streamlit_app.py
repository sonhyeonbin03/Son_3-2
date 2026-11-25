"""Transitional Streamlit entry point for the ReviewDesk layout migration.

This step preserves the initial frozen-Test viewer. It is not the target
fixed-B0 ReviewDesk and does not execute training or change model inputs.
"""
from pathlib import Path
import runpy
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ENTRY = CODE_ROOT / "app.py"


def main():
    # The original viewer resolves data, model references and review DB from
    # its own __file__. run_path preserves that location and its imports.
    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    if not LEGACY_ENTRY.is_file():
        raise FileNotFoundError(f"Initial review viewer not found: {LEGACY_ENTRY}")
    runpy.run_path(str(LEGACY_ENTRY), run_name="__main__")


if __name__ == "__main__":
    main()
