import copy
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = ROOT.name
CLOSED_CHAIN = MODEL.endswith("closed_chain")
STEP = ROOT.parent / "S7总装.step"
MATERIALS = HERE / f"{MODEL}.json"
SOURCE = json.loads(MATERIALS.read_text(encoding="utf-8"))
NODES = SOURCE["nodes"]
M_ROB = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
CENTER_X = NODES["/S7腰部:1/十字轴系:1/十字轴本轴:1"]["own"]["com_mm"][0]
O_CAD = np.array([CENTER_X, 0.0, -383.3])
DM6216P_OUTPUT_MOUNT_OFFSET_MM = 65.85157895
WRIST_PITCH_MASS_KG = 0.32
MAX_STL_BYTES = 2_000_000
GEOMETRY = {
    part["owner"]: part
    for part in json.loads((HERE / "geometry_facts.json").read_text(encoding="utf-8"))
}


def to_robot(point):
    return M_ROB @ (np.asarray(point) - O_CAD) / 1000.0


def fmt(values):
    return " ".join(f"{float(x):.16g}" for x in np.atleast_1d(values))


def dump(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def apply_head_pitch_dynamics(data, frame):
    settings = SOURCE["model_head_pitch"]
    mass = settings["mass_kg"]
    tensor = np.asarray(data["inertia_com"]) * (mass / data["mass"])
    data["mass"] = mass
    data["com_link"] = (frame @ settings["com_body_m"]).tolist()
    data["inertia_com"] = tensor.tolist()
    data["inertia_eigenvalues"] = np.linalg.eigvalsh(tensor).tolist()


def principal_inertia(tensor):
    moments, axes = np.linalg.eigh(tensor)
    axes = axes[:, ::-1].copy()
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return moments[::-1], Rotation.from_matrix(axes)


def find_node(prefix, marker):
    return next(
        key
        for key in NODES
        if key.startswith(prefix) and marker in key and NODES[key]["own"]
    )


def instance_origin(path):
    return np.array(NODES[path]["instance_to_root_mm"])[:3, 3]


def motor_spec(path, preferred_axis, output_offset_mm=0.0):
    transform = np.array(NODES[path]["instance_to_root_mm"])
    axis = M_ROB @ transform[:3, 1]
    axis *= np.sign(np.dot(axis, preferred_axis))
    origin = transform[:3, 3] + output_offset_mm * transform[:3, 1]
    return origin, axis / np.linalg.norm(axis)


def classify(path):
    clean = path.replace("(镜像)", "")
    if clean.startswith("/胸腔:1/"):
        return "waist_pitch_link"
    if clean.startswith("/头部:1/"):
        section = clean.split("/")[2]
        return {
            "yaw运动:1": "head_yaw_link",
            "pitch轴运动:1": "head_pitch_link",
            "yaw固定:1": "waist_pitch_link",
        }[section]
    if clean.startswith("/S7右臂总装:1/"):
        side = "left" if "(镜像)" in path.split("/")[1] else "right"
        section = clean.split("/")[2]
        sections = {
            "J1固定部分:1": "waist_pitch_link",
            "J1运动部分:1": f"{side}_shoulder_pitch_link",
            "J2运动部分:1": f"{side}_shoulder_roll_link",
            "J3运动部分:1": f"{side}_shoulder_yaw_link",
            "J4运动部分:1": f"{side}_elbow_link",
        }
        if section in sections:
            return sections[section]
        if "/执行器:1/" in clean:
            return f"{side}_wrist_pitch_link"
        if "/J7:1/" in clean:
            return f"{side}_wrist_yaw_link"
        if "单实体4310" in clean:
            return f"{side}_wrist_yaw_motor_link"
        if "/杆子本体:" in clean:
            lateral = abs(NODES[path]["own"]["com_mm"][0] - CENTER_X)
            wrist_lateral = abs(ORIGINS_CAD[f"{side}_wrist_yaw_link"][0] - CENTER_X)
            rod = "outer" if lateral > wrist_lateral else "inner"
            return f"{side}_wrist_yaw_{rod}_rod_link"
        return f"{side}_wrist_roll_link"
    if clean.startswith("/S7腰部:1/"):
        if "/下半部分:1/" in clean:
            return (
                "base_link"
                if "单实体DM 6248P:3" in clean or "YAW轴限位:1" in clean
                else "waist_yaw_link"
            )
        if "/十字轴系:1/" in clean:
            leaf = clean.rsplit("/", 1)[-1]
            owners = {
                "8X16X6轴承:1": "waist_pitch_link",
                "8X16X6轴承:2": "waist_pitch_link",
                "CBDBR8-5销轴螺丝:2": "waist_pitch_link",
                "定制磁铁螺丝:1": "waist_pitch_link",
                "8X16X6轴承:5": "waist_yaw_link",
                "8X16X6轴承:6": "waist_yaw_link",
                "CBDBR8-5销轴螺丝:5": "waist_yaw_link",
                "定制磁铁螺丝:2": "waist_yaw_link",
            }
            return owners.get(leaf, "waist_roll_link")
        if "/运动部分:1/" in clean:
            side = "right" if "/左半:1/" in clean else "left"
            part = "link_driven" if "/连杆:1" in clean else "motor"
            return f"waist_{side}_{part}_link"
        return "waist_pitch_link"
    raise ValueError(f"未分配 S7 零件: {path}")


def configuration(geometry=GEOMETRY):
    def output_center(path, radius, reference):
        centers = [
            np.array(circle[1:4])
            for circle in geometry[path]["circles"]
            if abs(circle[0] - radius) < 1e-4
        ]
        return min(centers, key=lambda center: np.linalg.norm(center - reference))

    origins = {"base_link": O_CAD.copy()}
    axes = {}
    sources = {}
    yaw_path = find_node("/S7腰部:1/下半部分:1/", "单实体DM 6248P:3")
    origins["waist_yaw_link"], axes["waist_yaw_link"] = motor_spec(yaw_path, [0, 0, 1])
    sources["waist_yaw_link"] = yaw_path
    center = np.array(NODES["/S7腰部:1/十字轴系:1/十字轴本轴:1"]["own"]["com_mm"])
    for name, axis in (("roll", [1, 0, 0]), ("pitch", [0, 1, 0])):
        origins[f"waist_{name}_link"] = center.copy()
        axes[f"waist_{name}_link"] = np.array(axis)
        sources[f"waist_{name}_link"] = "/S7腰部:1/十字轴系:1/十字轴本轴:1"
    for side, prefix in (("right", "/S7右臂总装:1/"), ("left", "/S7右臂总装(镜像):1/")):
        for name, section, preferred, output_offset in (
            ("shoulder_pitch", "J1固定部分", [0, 1, 0], DM6216P_OUTPUT_MOUNT_OFFSET_MM),
            ("shoulder_roll", "J1运动部分", [1, 0, 0], DM6216P_OUTPUT_MOUNT_OFFSET_MM),
            ("shoulder_yaw", "J2运动部分", [0, 0, 1], DM6216P_OUTPUT_MOUNT_OFFSET_MM),
            ("elbow", "J3运动部分", [0, 1, 0], DM6216P_OUTPUT_MOUNT_OFFSET_MM),
            ("wrist_roll", "J4运动部分", [1, 0, 0], DM6216P_OUTPUT_MOUNT_OFFSET_MM),
        ):
            path = next(
                key
                for key in NODES
                if key.startswith(prefix)
                and section in key
                and "单实体DM-J6216P" in key
            )
            link = f"{side}_{name}_link"
            origins[link], axes[link] = motor_spec(path, preferred, output_offset)
            sources[link] = path
        wrist_path = next(
            key
            for key in NODES
            if key.startswith(prefix) and "/J7" in key and "单实体4310" in key
        )
        yaw_motor_path = next(
            key
            for key in NODES
            if key.startswith(prefix) and "/J6" in key and "单实体4310" in key
        )
        wrist_center = np.array(
            [
                instance_origin(yaw_motor_path)[0],
                instance_origin(wrist_path)[1],
                instance_origin(wrist_path)[2],
            ]
        )
        yaw_output = find_node(prefix, "激进版传动杆")
        origins[f"{side}_wrist_yaw_link"] = output_center(
            yaw_output, 11.0, wrist_center
        )
        pitch = f"{side}_wrist_pitch_link"
        output = next(
            np.asarray(circle)
            for circle in geometry[wrist_path]["circles"]
            if abs(circle[0] - 17.4) < 1e-4
        )
        origins[pitch] = output[1:4]
        pitch_axis = M_ROB @ output[4:7]
        axes[pitch] = pitch_axis * np.sign(pitch_axis[1])
        axes[f"{side}_wrist_yaw_link"] = np.array([0, 0, 1])
        sources[f"{side}_wrist_yaw_link"] = yaw_output
        sources[pitch] = wrist_path
        origins[f"{side}_wrist_yaw_motor_link"] = instance_origin(yaw_motor_path)
        for rod in ("inner", "outer"):
            origins[f"{side}_wrist_yaw_{rod}_rod_link"] = wrist_center.copy()
    for name, prefix, marker, axis, offset in (
        (
            "head_yaw",
            "/头部:1/yaw固定:1/",
            "单实体DM",
            [0, 0, 1],
            DM6216P_OUTPUT_MOUNT_OFFSET_MM,
        ),
        ("head_pitch", "/头部:1/yaw运动:1/", "单实体4310", [0, 1, 0], 0.0),
    ):
        path = find_node(prefix, marker)
        link = f"{name}_link"
        origins[link], axes[link] = motor_spec(path, axis, offset)
        sources[link] = path
    loops = []
    for side, half, motor_instance in (("right", "左半", "5"), ("left", "右半", "4")):
        prefix = f"/S7腰部:1/运动部分:1/{half}:1/"
        bearings = [
            key
            for key in NODES
            if key.startswith(prefix)
            and NODES[key]["own"]
            and NODES[key]["name"].replace("(镜像)", "") == "ge8c"
        ]
        upper, lower = sorted(
            bearings, key=lambda key: NODES[key]["own"]["com_mm"][2], reverse=True
        )
        motor_path = find_node(
            "/S7腰部:1/上半部分:1/", f"单实体DM 6248P:{motor_instance}"
        )
        motor = f"waist_{side}_motor_link"
        rod = f"waist_{side}_link_driven_link"
        origins[motor] = instance_origin(motor_path)
        axes[motor], sources[motor] = np.array([1, 0, 0]), motor_path
        origins[rod] = np.array(NODES[lower]["own"]["com_mm"])
        anchor = to_robot(NODES[upper]["own"]["com_mm"])
        loops.append(
            {
                "name": f"waist_{side}_parallel_loop",
                "body1": motor,
                "body2": rod,
                "anchor_body1_m": (anchor - to_robot(origins[motor])).tolist(),
                "anchor_body2_m": (anchor - to_robot(origins[rod])).tolist(),
                "anchor_robot_m": anchor.tolist(),
                "lower_bearing_path": lower,
                "upper_bearing_path": upper,
            }
        )
    return origins, axes, sources, loops


ORIGINS_CAD, AXES, AXIS_SOURCES, LOOPS = configuration()


class LinkData(TypedDict):
    origin: list[float]
    origin_cad_mm: list[float]
    mass: float
    com_link: list[float]
    inertia_com: list[list[float]]
    inertia_eigenvalues: list[float]
    nparts: int
    source_paths: list[str]


def part_masses(name, paths):
    masses = np.array([NODES[path]["own"]["mass_kg"] for path in paths])
    if name.endswith("_wrist_pitch_link"):
        hand = next(index for index, path in enumerate(paths) if "Wuji Hand" in path)
        masses[hand] = WRIST_PITCH_MASS_KG - (masses.sum() - masses[hand])
        if masses[hand] <= 0:
            raise ValueError(f"{name}: 转接件与相机架已超过腕部总质量")
    return masses


def source_links(geometry=GEOMETRY, origins=ORIGINS_CAD):
    groups = {}
    for path, node in NODES.items():
        if node["own"] is not None:
            groups.setdefault(classify(path), []).append(path)
    links: dict[str, LinkData] = {}
    for link, paths in sorted(groups.items()):
        origin = to_robot(origins[link])
        parts = [NODES[path]["own"] for path in paths]
        masses = part_masses(link, paths)
        centers = np.array([to_robot(geometry[path]["com_mm"]) for path in paths])
        mass = (
            WRIST_PITCH_MASS_KG if link.endswith("_wrist_pitch_link") else masses.sum()
        )
        center = np.sum(masses[:, None] * centers, axis=0) / mass
        inertia = np.zeros((3, 3))
        for part, part_mass, part_center in zip(parts, masses, centers):
            xx, yy, zz, xy, xz, yz = part["inertia_kg_m2"]
            tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * (
                part_mass / part["mass_kg"]
            )
            displacement = part_center - center
            inertia += M_ROB @ tensor @ M_ROB.T + part_mass * (
                np.dot(displacement, displacement) * np.eye(3)
                - np.outer(displacement, displacement)
            )
        links[link] = {
            "origin": origin.tolist(),
            "origin_cad_mm": origins[link].tolist(),
            "mass": float(mass),
            "com_link": (center - origin).tolist(),
            "inertia_com": inertia.tolist(),
            "inertia_eigenvalues": np.linalg.eigvalsh(inertia).tolist(),
            "nparts": len(paths),
            "source_paths": paths,
        }
    metadata = {
        "step": STEP.name,
        "dynamics": MATERIALS.name,
        "coordinate_map": M_ROB.tolist(),
        "cad_origin_mm": O_CAD.tolist(),
        "base_datum": "S7 中轴 X，Y=0，沿用参考模型 Z=-383.3 mm 的基座坐标基准",
        "waist_topology": "yaw_roll_pitch",
        "waist_axis_status": "CAD 圆轴核对：下支板 Y 轴为 roll，上夹座 X 轴为 pitch；共轴误差通过 audit_joint_axes.py 核对",
        "wrist_topology": "serial_roll_yaw_pitch_with_fixed_transmission_parts",
        "head_topology": "yaw_pitch",
        "part_inertia_reference": "center_of_mass_in_fusion_root_component",
        "part_com_source": "step_volume_properties",
        "wrist_pitch_mass_kg": WRIST_PITCH_MASS_KG,
        "mass_accounting": "sum_nodes_own_only",
        "source_mass_kg": float(
            sum(node["own"]["mass_kg"] for node in NODES.values() if node["own"])
        ),
        "generated_mass_kg": float(sum(link["mass"] for link in links.values())),
        "fusion_hits": sum(len(link["source_paths"]) for link in links.values()),
        "fusion_total": sum(node["own"] is not None for node in NODES.values()),
        "mesh_status": "pending_step_export",
    }
    return {"metadata": metadata, "links": links}


def merge_link(links, parent, child):
    target, source = links[parent], links.pop(child)
    offset = np.array(source["origin"]) - np.array(target["origin"])
    m1, m2 = target["mass"], source["mass"]
    c1, c2 = np.array(target["com_link"]), np.array(source["com_link"]) + offset
    delta = c2 - c1
    tensor = (
        np.array(target["inertia_com"])
        + np.array(source["inertia_com"])
        + m1
        * m2
        / (m1 + m2)
        * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
    )
    target.update(
        mass=m1 + m2,
        com_link=(c1 + m2 / (m1 + m2) * delta).tolist(),
        inertia_com=tensor.tolist(),
        inertia_eigenvalues=np.linalg.eigvalsh(tensor).tolist(),
        nparts=target["nparts"] + source["nparts"],
    )
    target["source_paths"].extend(source["source_paths"])


def model_links(payload):
    links = copy.deepcopy(payload["links"])
    for side in ("right", "left"):
        for part in ("motor", "inner_rod", "outer_rod"):
            merge_link(
                links, f"{side}_wrist_roll_link", f"{side}_wrist_yaw_{part}_link"
            )
        if not CLOSED_CHAIN:
            merge_link(links, "waist_pitch_link", f"waist_{side}_motor_link")
            merge_link(links, "waist_pitch_link", f"waist_{side}_link_driven_link")
    return links


def body_tree():
    tree = {
        "base_link": (None, None),
        "waist_yaw_link": ("base_link", "waist_motor"),
        "waist_roll_link": ("waist_yaw_link", "closed_chain_waist_motor"),
        "waist_pitch_link": ("waist_roll_link", "closed_chain_waist_motor"),
    }
    if CLOSED_CHAIN:
        for side in ("right", "left"):
            tree[f"waist_{side}_link_driven_link"] = ("waist_yaw_link", "passive_joint")
            tree[f"waist_{side}_motor_link"] = ("waist_pitch_link", "waist_motor")
    for side in ("right", "left"):
        parent = "waist_pitch_link"
        for part in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_yaw",
            "wrist_pitch",
        ):
            link = f"{side}_{part}_link"
            tree[link] = (
                parent,
                "wrist_motor" if part in ("wrist_yaw", "wrist_pitch") else "arm_motor",
            )
            parent = link
    tree["head_yaw_link"] = ("waist_pitch_link", "arm_motor")
    tree["head_pitch_link"] = ("head_yaw_link", "wrist_motor")
    return tree


def joint_frames(tree):
    frames = {}
    for name, (parent, _) in tree.items():
        frame = (
            np.eye(3)
            if parent is None or name.endswith("_shoulder_roll_link")
            else frames[parent]
        )
        if name in AXES:
            axis = frame.T @ AXES[name]
            index = np.argmax(np.abs(axis))
            local_axis = np.eye(3)[index] * np.sign(axis[index])
            alignment = Rotation.align_vectors([axis], [local_axis])[0]
            frame = frame @ alignment.as_matrix()
        frames[name] = frame
    for side in ("right", "left"):
        elbow = f"{side}_elbow_link"
        wrist = f"{side}_wrist_roll_link"
        forearm = M_ROB @ (ORIGINS_CAD[wrist] - ORIGINS_CAD[elbow])
        frames[elbow] = Rotation.align_vectors(
            [AXES[elbow], forearm], [[0, 1, 0], [1, 0, 0]], weights=[np.inf, 1]
        )[0].as_matrix()
    return frames


def camera_frame(parent, position_cad, forward_cad, source, up_cad=(0, 0, 1)):
    forward = M_ROB @ np.asarray(forward_cad)
    forward /= np.linalg.norm(forward)
    left = np.cross(M_ROB @ up_cad, forward)
    left /= np.linalg.norm(left)
    return {
        "parent": parent,
        "pos": (to_robot(position_cad) - to_robot(ORIGINS_CAD[parent])).tolist(),
        "fovy": "100",
        "resolution": [640, 480],
        "mount_source": source,
        "forward_robot": forward.tolist(),
        "left_robot": left.tolist(),
        "status": "CAD 安装孔与安装面确定方向，光心沿面外偏置 3 mm；STEP 无镜头实体，内参及偏置为仿真假设，待实物标定",
    }


def sensor_frames():
    cameras, hand_mounts = {}, {}
    for side, prefix in (("right", "/S7右臂总装:1/"), ("left", "/S7右臂总装(镜像):1/")):
        camera = find_node(prefix, "相机架")
        fact = GEOMETRY[camera]
        holes = np.array(
            [
                circle
                for circle in fact["circles"]
                if abs(circle[0] - 2.5) < 1e-4 and abs(circle[5]) > 0.9
            ]
        )
        front = holes[holes[:, 2] < holes[:, 2].mean()]
        normal = front[0, 4:7].copy()
        normal *= -np.sign(normal[1])
        normal /= np.linalg.norm(normal)
        position = front[:, 1:4].mean(axis=0) + 3 * normal
        lower, upper = front[np.argsort(front[:, 3]), 1:4]
        link = f"{side}_wrist_pitch_link"
        cameras[f"{side}_wrist_camera"] = camera_frame(
            link, position, normal, camera, upper - lower
        )
        hand = find_node(prefix, "URDF 单实体 Wuji Hand")
        hand_mounts[side] = {
            "parent": link,
            "pos": (
                to_robot(instance_origin(hand)) - to_robot(ORIGINS_CAD[link])
            ).tolist(),
            "source": hand,
        }
    path = "/头部:1/pitch轴运动:1/相机固定横板:2"
    fact = GEOMETRY[path]
    holes = np.array(
        [circle for circle in fact["circles"] if abs(circle[0] - 8) < 1e-4]
    )
    front = holes[holes[:, 2] < holes[:, 2].mean()]
    for side, circle in zip(("right", "left"), sorted(front, key=lambda item: item[1])):
        normal = circle[4:7].copy()
        normal *= -np.sign(normal[1])
        normal /= np.linalg.norm(normal)
        cameras[f"head_{side}_camera"] = camera_frame(
            "head_pitch_link", circle[1:4] + 3 * normal, normal, path
        )
        cameras[f"head_{side}_camera"]["fovy"] = "125"
    return cameras, hand_mounts
