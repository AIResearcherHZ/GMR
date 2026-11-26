import copy
import json
from pathlib import Path

import numpy as np
import trimesh
from mesh_tools import MAX_STL_BYTES, stl_bytes
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT.parent / "Semi_MetalBrew_LV1"


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    reference = json.loads((HERE / "reference_config.json").read_text())
    original = json.loads((HERE / "reference_links.json").read_text())
    source = json.loads((SOURCE / "tools/links.json").read_text())
    ledger = json.loads((SOURCE / "tools/design_ledger.json").read_text())
    facts = json.loads((SOURCE / "tools/geometry_facts.json").read_text())
    materials = json.loads((SOURCE / ledger["dynamics_source"]).read_text())["nodes"]
    config = copy.deepcopy(reference)
    config["hand_mounts"] = {}
    base = original["links"]["base_link"]
    base_path = ROOT / "meshes" / "base_link.STL"
    base_mesh = trimesh.load_mesh(base_path, process=False)
    assert isinstance(base_mesh, trimesh.Trimesh)
    base_size = base_path.stat().st_size
    if base_size >= MAX_STL_BYTES:
        raise ValueError(f"底座 STL 超出大小限制: {base_size} 字节")
    base.update(
        triangles=len(base_mesh.faces),
        stl_bytes=base_size,
        maximum_stl_bytes=base_size,
        bbox_mesh_robot=base_mesh.bounds.tolist(),
        bbox_max_error_m=float(
            np.max(np.abs(base_mesh.bounds - base["bbox_step_robot"]))
        ),
    )
    base["decimation_bbox_error_m"] = base["bbox_max_error_m"]
    links = {"base_link": base}
    mapping = np.asarray(config["coordinate_map"])
    datum = np.asarray(config["cad_origin_mm"])
    transforms = {}
    for side in ("right", "left"):
        shoulder = f"{side}_shoulder_pitch_link"
        old_axis = np.asarray(reference["links"][shoulder]["axis"])
        source_axis = np.asarray(ledger["joint_axes_robot"][shoulder])
        angle = np.arctan2(old_axis[2], old_axis[1]) - np.arctan2(
            -source_axis[2], -source_axis[1]
        )
        mounting_rotation = Rotation.from_rotvec([angle, 0, 0]).as_matrix()
        source_shoulder = source["links"][shoulder]
        mount_path = next(
            path for path in source_shoulder["source_paths"] if "J1J2连接座" in path
        )
        mount = next(part for part in facts if part["owner"] == mount_path)
        circles = [
            np.array(circle[1:4])
            for circle in mount["circles"]
            if abs(circle[0] - 21) < 1e-4
        ]
        motor_cad = np.asarray(source_shoulder["origin_cad_mm"])
        pivot_cad = min(circles, key=lambda center: np.linalg.norm(center - motor_cad))
        cad_rotation = np.asarray(source["metadata"]["coordinate_map"])
        pivot = cad_rotation @ (pivot_cad - source["metadata"]["cad_origin_mm"]) / 1000
        target = np.asarray(original["links"][shoulder]["origin"])
        roll_key = f"{side}_shoulder_roll_link"
        yaw_key = f"{side}_shoulder_yaw_link"
        roll_center = (
            mounting_rotation
            @ (np.asarray(source["links"][roll_key]["origin"]) - pivot)
            + target
        )
        roll_axis = mounting_rotation @ np.asarray(ledger["joint_axes_robot"][roll_key])
        yaw_axis = mounting_rotation @ np.asarray(ledger["joint_axes_robot"][yaw_key])
        target_yaw_axis = np.asarray(reference["links"][yaw_key]["axis"])
        roll_angle = np.arctan2(
            np.dot(roll_axis, np.cross(yaw_axis, target_yaw_axis)),
            np.dot(yaw_axis, target_yaw_axis),
        )
        roll_rotation = Rotation.from_rotvec(roll_axis * roll_angle).as_matrix()
        arm_rotation = roll_rotation @ mounting_rotation
        origin_shifts = {}
        origin_sources = {}
        elbow = f"{side}_elbow_link"
        for key in (
            roll_key,
            yaw_key,
            f"{side}_wrist_roll_link",
        ):
            motor = next(
                part for part in facts if part["owner"] == ledger["joint_sources"][key]
            )
            source_origin = np.asarray(source["links"][key]["origin"])
            source_axis = np.asarray(ledger["joint_axes_robot"][key])
            flange_datum = np.asarray(materials[motor["owner"]]["instance_to_root_mm"])[
                :3, 3
            ]
            flange_circles = [
                circle for circle in motor["circles"] if abs(circle[0] - 21) < 1e-4
            ]
            flange_circle = max(
                flange_circles,
                key=lambda circle: abs(
                    np.dot(
                        cad_rotation @ (np.asarray(circle[1:4]) - flange_datum),
                        source_axis,
                    )
                ),
            )
            flange_point = (
                cad_rotation
                @ (np.asarray(flange_circle[1:4]) - source["metadata"]["cad_origin_mm"])
                / 1000
            )
            origin_shifts[key] = arm_rotation @ (
                source_axis * np.dot(flange_point - source_origin, source_axis)
            )
            origin_sources[key] = {
                "owner": motor["owner"],
                "output_flange_circle_cad_mm": flange_circle,
                "definition": "电机输出法兰面中心，投影到原旋转轴线",
            }
        wrist_yaw = f"{side}_wrist_yaw_link"
        source_origin = np.asarray(source["links"][wrist_yaw]["origin"])
        source_axis = np.asarray(ledger["joint_axes_robot"][wrist_yaw])
        bearing, bearing_circle = max(
            (
                (part, circle)
                for part in facts
                if part["owner"] in source["links"][wrist_yaw]["source_paths"]
                and "J7耳座" in part["owner"]
                for circle in part["circles"]
                if abs(circle[0] - 10) < 1e-4
            ),
            key=lambda item: np.dot(cad_rotation @ item[1][1:4], source_axis),
        )
        bearing_point = (
            cad_rotation
            @ (np.asarray(bearing_circle[1:4]) - source["metadata"]["cad_origin_mm"])
            / 1000
        )
        origin_shifts[wrist_yaw] = arm_rotation @ (
            source_axis * np.dot(bearing_point - source_origin, source_axis)
        )
        origin_sources[wrist_yaw] = {
            "owner": bearing["owner"],
            "bearing_circle_cad_mm": bearing_circle,
            "definition": "连杆传动输出侧耳座转轴端面中心，投影到原旋转轴线",
        }
        transforms[side] = {
            "rotation": mounting_rotation.tolist(),
            "source_pivot_m": pivot.tolist(),
            "target_pivot_m": target.tolist(),
            "mount_source": mount_path,
            "shoulder_roll_reference_rotation_deg": float(np.rad2deg(roll_angle)),
            "shoulder_roll_center_m": (roll_center + origin_shifts[roll_key]).tolist(),
            "arm_rotation": arm_rotation.tolist(),
            "axis_reference": f"reference_config.json:links.{yaw_key}.axis",
        }
        for key, data in source["links"].items():
            if not key.startswith(f"{side}_"):
                continue
            link_rotation = mounting_rotation if key == shoulder else arm_rotation
            entry = copy.deepcopy(data)
            mounted_origin = (
                mounting_rotation @ (np.asarray(data["origin"]) - pivot) + target
            )
            origin = (
                target
                if key == shoulder
                else roll_rotation @ (mounted_origin - roll_center) + roll_center
            )
            local_offset = mounted_origin - target if key == shoulder else np.zeros(3)
            if key in origin_shifts:
                origin += origin_shifts[key]
                local_offset = -origin_shifts[key]
            entry["s7_rigid_rotation"] = link_rotation.tolist()
            entry["s7_local_translation"] = local_offset.tolist()
            entry["origin"] = origin.tolist()
            entry["com_link"] = (
                link_rotation @ np.asarray(data["com_link"]) + local_offset
            ).tolist()
            tensor = link_rotation @ np.asarray(data["inertia_com"]) @ link_rotation.T
            entry["inertia_com"] = tensor.tolist()
            entry["inertia_eigenvalues"] = np.linalg.eigvalsh(tensor).tolist()
            (filename,) = data["mesh_files"]
            (offset,) = data["mesh_origins"]
            mesh = trimesh.load_mesh(SOURCE / "meshes" / filename, process=False)
            assert isinstance(mesh, trimesh.Trimesh)
            mesh_offset = link_rotation @ offset
            mesh.vertices = np.asarray(mesh.vertices) @ link_rotation.T + local_offset
            source_bounds = mesh.bounds + mesh_offset
            entry["source_triangles"] = len(mesh.faces)
            path = ROOT / "meshes" / f"{key}.STL"
            size = path.write_bytes(stl_bytes(mesh))
            entry.update(
                mesh_files=[path.name],
                mesh_origins=[mesh_offset.tolist() if any(offset) else offset],
                triangles=len(mesh.faces),
                maximum_stl_bytes=size,
                stl_bytes=size,
                bbox_max_error_m=data["bbox_max_error_m"],
                decimation_bbox_error_m=0.0,
                bbox_step_local_m=source_bounds.tolist(),
                bbox_mesh_local_m=(mesh.bounds + mesh_offset).tolist(),
            )
            links[key] = entry
            spec = config["links"][key]
            spec["origin_cad_mm"] = (mapping.T @ origin * 1000 + datum).tolist()
            if key in origin_sources:
                spec["origin_source"] = origin_sources[key]
            if key == elbow:
                source_frame = Rotation.from_euler(
                    "xyz", ledger["link_frames"][key]["rotation_from_cad_frame_rpy"]
                )
                spec["frame_x"] = (
                    link_rotation @ source_frame.apply([1, 0, 0])
                ).tolist()
                spec["origin_source"] = {
                    "owner": ledger["joint_sources"][key],
                    "position_s7_cad_mm": ledger["joint_origins_cad_mm"][key],
                    "definition": "肘电机输出轴与 J4J5 连接板装配面的交点",
                }
            spec["source_prefixes"] = data["source_paths"]
            axis = old_axis.copy()
            if key != shoulder:
                unclocked = mounting_rotation @ np.asarray(
                    ledger["joint_axes_robot"][key]
                )
                sign = np.sign(np.dot(unclocked, reference["links"][key]["axis"]))
                axis = (
                    link_rotation @ np.asarray(ledger["joint_axes_robot"][key]) * sign
                )
            direction = np.sign(axis[np.argmax(np.abs(axis))])
            axis *= direction
            if direction < 0:
                lower, upper = spec["range"]
                spec["range"] = [-upper, -lower]
            spec["axis"] = axis.tolist()
            spec["axis_source"] = {
                "s7_path": ledger["joint_sources"][key],
                "mount_transform": side,
            }
            for field in (
                "mirror_source",
                "geometry_rotation",
                "rigid_assignment",
                "original_step_origin_cad_mm",
            ):
                spec.pop(field, None)
        mount = ledger["hand_mounts"][side]
        parent = mount["parent"]
        config["hand_mounts"][side] = {
            "parent": parent,
            "position_m": (arm_rotation @ mount["pos"]).tolist(),
            "source": mount["source"],
        }
        camera = ledger["cameras"][f"{side}_wrist_camera"]
        forward = arm_rotation @ camera["forward_robot"]
        left = arm_rotation @ camera["left_robot"]
        if np.cross(forward, left)[2] < 0:
            left = -left
        config["cameras"][f"{side}_wrist_camera"] = {
            "parent": camera["parent"],
            "position_m": (arm_rotation @ camera["pos"]).tolist(),
            "xyaxes": np.concatenate((forward, left)).tolist(),
            "fovy_deg": float(camera["fovy"]),
            "resolution": camera["resolution"],
        }
    filenames = {name for link in links.values() for name in link["mesh_files"]}
    for path in (ROOT / "meshes").glob("*.STL"):
        if path.name not in filenames:
            path.unlink()
    config["arm_mount_transforms"] = transforms
    config["assumptions"] = [
        "关节正角遵循右手定则；零位轴向的主分量取正，roll 为 +X、pitch 与 elbow 为 +Y、yaw 为 +Z，肩 pitch 保留安装倾角。",
        "基座网格、质量惯量、肩部安装位置与轴线、电机参数及关节限位保持原双臂配置。",
        "以用户提供的洪佳伟.jpg 作为默认装配姿态参考，全部 14 个关节零位为 0；保留 S7 导出实体和肘部原装配角，肩部安装轴沿用原双臂数据，肩 roll 围绕实际轴心旋转以对齐 reference_config.json 中的肩 yaw 轴，恢复上臂抬起、前臂前伸的姿态；单张图片不提供精确三维角度，坐标依据现有 CAD 导出记录，不是实物零位标定。",
        "网格、关节原点及轴向、质心、完整惯量、手掌安装基准、腕部相机光心与光轴随同一刚性变换同步更新。",
        "腕部为七轴串联等效，传动杆与驱动曲柄刚性并入 wrist_roll。",
        "肘关节局部 Y 沿电机输出轴，局部 X 沿肘至 wrist_roll 输出端连线在垂直于 Y 的平面内的投影。",
        "相机由新 S7 支架安装孔确定方向，3 mm 光心偏置及内参为仿真假设；手掌安装基准取 CAD 手掌实例原点，均待实物标定。",
        "直接保留两侧 CAD 数据的制造设计差异，不伪造严格镜像。",
    ]
    config["symmetry"] = {
        "source_policy": "两侧分别使用 S7 原始数据",
        "robot_reflection": reference["symmetry"]["robot_reflection"],
    }
    config["camera_mount"] = {
        "source": "../Semi_MetalBrew_LV1/tools/design_ledger.json",
        "image_up": "沿 CAD 支架安装孔连线，零位取朝底座上方的一端，随腕部转动。",
        "calibration_status": "安装面估计，待实物标定",
    }
    metadata = copy.deepcopy(source["metadata"])
    generated_mass = sum(link["mass"] for link in links.values())
    metadata.update(
        source_mass_kg=links["base_link"]["mass"]
        + sum(
            materials[path]["own"]["mass_kg"]
            for key, link in links.items()
            if key != "base_link"
            for path in link["source_paths"]
        ),
        generated_mass_kg=generated_mass,
        arm_source="S7总装.step",
        base_source="reference_links.json",
        arm_mount_transforms=transforms,
    )
    dump(HERE / "model_config.json", config)
    dump(HERE / "links.json", {"metadata": metadata, "links": links})
    print(f"S7 双臂: {generated_mass:.9f} kg")


if __name__ == "__main__":
    main()
