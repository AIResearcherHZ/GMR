import argparse
import runpy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="根据双臂 tools/model_config.json 和 tools/links.json 同步生成 URDF、MJCF 与场景。"
    )
    parser.parse_args()
    runpy.run_path(
        str(Path(__file__).resolve().parent / "tools" / "build_urdf_mjcf.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
