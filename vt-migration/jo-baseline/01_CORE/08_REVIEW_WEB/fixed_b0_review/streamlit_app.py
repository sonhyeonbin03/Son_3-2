"""Run the full fixed-B0 review app through the existing Streamlit entry point."""
from pathlib import Path
import runpy
import sys


CODE_ROOT = Path(__file__).resolve().parent
for directory in (CODE_ROOT.parent, CODE_ROOT):
    location = str(directory)
    if location in sys.path:
        sys.path.remove(location)
    sys.path.insert(0, location)


if __name__ == "__main__":
    runpy.run_path(str(CODE_ROOT / "app" / "streamlit_app.py"), run_name="__main__")
