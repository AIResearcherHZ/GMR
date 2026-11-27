import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="将 MetalBrew 重定向动作渲染为同名 MP4"
    )
    parser.add_argument("motion", type=Path)
    args = parser.parse_args()
    path = args.motion.resolve()
    root = Path(__file__).resolve().parent
    robot = path.relative_to(root / "output").parts[0]
    xml = root.parent / "assets" / robot / f"scene_{robot}.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    with np.load(path) as motion:
        qpos = motion["qpos"]
        fps = float(motion["fps"])
        names = motion["joint_names"].tolist()
    if names != [model.joint(i).name for i in range(model.njnt)] or not len(qpos):
        raise ValueError(f"动作关节与模型不匹配或动作为空：{path}")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = model.stat.center
    camera.distance = 1.35
    camera.azimuth = 38
    camera.elevation = -12
    options = mujoco.MjvOption()
    options.geomgroup[2] = 0
    output = path.with_suffix(".mp4")
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"avc1"), fps, (640, 480)
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法打开 H.264 视频编码器：{output}")
        try:
            for frame in qpos:
                data.qpos[:] = frame
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_camlight(model, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
    print(output)


if __name__ == "__main__":
    main()
