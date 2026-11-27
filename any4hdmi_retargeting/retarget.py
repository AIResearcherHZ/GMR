import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mink
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOTS = ("Semi_MetalBrew_LV1", "MetalBrew_LV1_Dual_Arm")


def frame_task(name, position, orientation):
    return mink.FrameTask(
        frame_name=name,
        frame_type="body",
        position_cost=position,
        orientation_cost=orientation,
        lm_damping=1,
    )


class Converter:
    def __init__(self, robot, iterations):
        from general_motion_retargeting.motion_retarget import solve_frame_tasks

        self.solve = solve_frame_tasks
        self.iterations = iterations
        self.source = mujoco.MjModel.from_xml_path(str(HERE / "g1_fk.xml"))
        self.data = mujoco.MjData(self.source)
        mujoco.mj_kinematics(self.source, self.data)
        xml = HERE.parent / "assets" / robot / f"{robot}.xml"
        self.target = mujoco.MjModel.from_xml_path(str(xml))
        self.config = mink.Configuration(self.target)
        self.limits = [mink.ConfigurationLimit(self.target)]
        self.names = [self.target.joint(i).name for i in range(self.target.njnt)]
        self.source_names = [
            "root_tx",
            "root_ty",
            "root_tz",
            "root_qw",
            "root_qx",
            "root_qy",
            "root_qz",
            *(self.source.joint(i).name for i in range(1, self.source.njnt)),
        ]
        semi = robot == ROBOTS[0]
        self.axes = np.eye(3) if semi else np.diag([1.0, -1.0, -1.0])
        self.reference = self.source.body("pelvis" if semi else "torso_link").id
        self.torso = self.source.body("torso_link").id
        torso_name = "waist_pitch_link" if semi else "base_link"
        neutral = self.config.data
        self.pivot = neutral.body(torso_name).xpos.copy()
        self.torso_task = frame_task(torso_name, 0, 3) if semi else None
        self.tasks = [self.torso_task] if semi else []
        self.arms = []
        for side in ("left", "right"):
            segments = ("shoulder_pitch_link", "elbow_link", "wrist_yaw_link")
            ids = [self.source.body(f"{side}_{s}").id for s in segments]
            target_names = [f"{side}_{s}" for s in (*segments[:2], "wrist_pitch_link")]
            points = np.array([neutral.body(name).xpos for name in target_names])
            source_vectors = np.diff(self.data.xpos[ids], axis=0)
            target_vectors = np.diff(points, axis=0)
            scale = np.linalg.norm(target_vectors, axis=1) / np.linalg.norm(
                source_vectors, axis=1
            )
            drivers = [self.source.body(f"{side}_shoulder_yaw_link").id, ids[1]]
            rotation = self.data.xmat[drivers].reshape(2, 3, 3)
            delta = target_vectors @ self.axes - scale[:, None] * source_vectors
            offsets = (rotation.transpose(0, 2, 1) @ delta[:, :, None]).reshape(2, 3)
            wrist_offset = (
                self.data.xmat[ids[2]].reshape(3, 3).T
                @ self.axes.T
                @ neutral.body(target_names[2]).xmat.reshape(3, 3)
            )
            elbow = frame_task(target_names[1], 6, 0)
            wrist = frame_task(target_names[2], 12, 2)
            self.tasks.extend((elbow, wrist))
            self.arms.append(
                (
                    ids,
                    drivers,
                    scale[:, None],
                    offsets[:, :, None],
                    points[0] - self.pivot,
                    wrist_offset,
                    elbow,
                    wrist,
                )
            )

    def frame(self, qpos, iterations):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.source, self.data)
        rotations = self.data.xmat.reshape(-1, 3, 3)
        basis = self.axes @ rotations[self.reference].T
        torso = basis @ rotations[self.torso] @ self.axes.T
        if self.torso_task is not None:
            self.torso_task.set_target(
                mink.SE3.from_rotation_and_translation(
                    mink.SO3.from_matrix(torso), self.pivot
                )
            )
        for (
            ids,
            drivers,
            scale,
            offsets,
            anchor,
            wrist_offset,
            elbow,
            wrist,
        ) in self.arms:
            vectors = np.diff(self.data.xpos[ids], axis=0) * scale
            vectors += (rotations[drivers] @ offsets).reshape(2, 3)
            elbow_pos = self.pivot + torso @ anchor + basis @ vectors[0]
            wrist_pos = elbow_pos + basis @ vectors[1]
            wrist_rot = mink.SO3.from_matrix(basis @ rotations[ids[2]] @ wrist_offset)
            elbow.set_target(mink.SE3.from_translation(elbow_pos))
            wrist.set_target(
                mink.SE3.from_rotation_and_translation(wrist_rot, wrist_pos)
            )
        self.solve(self.config, self.tasks, "daqp", 0.01, self.limits, iterations)
        return self.config.data.qpos

    def convert(self, job):
        path, dest, names, fps = job
        with np.load(path, allow_pickle=False) as motion:
            source = motion["qpos"]
        if (
            source.ndim != 2
            or source.shape != (len(source), len(names))
            or not np.isfinite(source).all()
        ):
            raise ValueError(f"动作数组与清单不符或含非有限值：{path}")
        if names != self.source_names:
            source = source[:, [names.index(name) for name in self.source_names]]
        result = np.empty((len(source), self.target.nq), dtype=np.float32)
        self.config.update(self.target.qpos0)
        for i, row in enumerate(source):
            result[i] = self.frame(
                row, max(11, self.iterations) if i == 0 else self.iterations
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix(f".{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as file:
                np.savez(file, qpos=result, fps=fps, joint_names=self.names)
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
        return len(source)


def init_worker(robot, iterations):
    global converter
    converter = Converter(robot, iterations)


def convert_file(job):
    return converter.convert(job)


def main():
    parser = argparse.ArgumentParser(description="Any4HDMI G1 FK → MetalBrew GMR")
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument(
        "source", type=Path, nargs="?", default=Path.home() / "Desktop/any4hdmi"
    )
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--pattern", default="*.npz", help="目录批量转换的文件名模式")
    parser.add_argument("--iterations", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.iterations) < 1:
        parser.error("--workers 和 --iterations 必须是正整数")
    source = args.source.resolve()
    manifests = (
        [source / "manifest.json"]
        if (source / "manifest.json").is_file()
        else sorted(source.glob("*/manifest.json"))
    )
    if source.is_file():
        manifests = [
            parent / "manifest.json"
            for parent in source.parents
            if (parent / "manifest.json").is_file()
        ][:1]
    if not manifests:
        parser.error(f"未找到数据集清单：{source}")
    jobs = []
    output = HERE / "output" / args.robot
    for path in manifests:
        manifest = json.loads(path.read_text())
        names = manifest["qpos_names"]
        if len(names) != 36 or len(set(names)) != 36:
            parser.error(f"G1 qpos 清单无效：{path}")
        fps = 1 / manifest["timestep"]
        folder = path.parent / manifest["motions_subdir"]
        if source.is_file() and (
            source.suffix != ".npz" or not source.is_relative_to(folder)
        ):
            parser.error(f"请选择 {folder} 内的 NPZ 动作")
        motions = [source] if source.is_file() else sorted(folder.rglob(args.pattern))
        if not motions:
            parser.error(f"未找到动作：{folder}")
        jobs.extend(
            (motion, output / path.parent.name / motion.relative_to(folder), names, fps)
            for motion in motions
        )
    start = perf_counter()
    workers = min(args.workers, len(jobs))
    if workers == 1:
        frames = sum(map(Converter(args.robot, args.iterations).convert, jobs))
    else:
        with ProcessPoolExecutor(
            workers, initializer=init_worker, initargs=(args.robot, args.iterations)
        ) as pool:
            frames = sum(pool.map(convert_file, jobs, chunksize=1))
    print(
        f"{len(jobs)} 个动作，{frames} 帧，{frames / (perf_counter() - start):.1f} 帧/秒 → {output}"
    )


if __name__ == "__main__":
    main()
