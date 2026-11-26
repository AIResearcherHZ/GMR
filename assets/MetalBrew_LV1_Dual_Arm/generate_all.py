import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for name in ("step_export_links.py", "build_urdf_mjcf.py", "validate_generated.py"):
        runpy.run_path(str(ROOT / "tools" / name), run_name="__main__")


if __name__ == "__main__":
    main()
