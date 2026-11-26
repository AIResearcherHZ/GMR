import runpy
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent / "tools"
sys.path.insert(0, str(TOOLS))
runpy.run_path(str(TOOLS / "build_urdf_mjcf.py"), run_name="__main__")
