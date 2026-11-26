import json
import math
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOINT_DYNAMICS = {
    "arm_motor": ("0.035", "0.29"),
    "wrist_motor": ("0.00769", "0.0947"),
}


def fmt(values):
    return " ".join(format(float(value), ".16g") for value in values)


def write_xml(path, root):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main():
    config = json.loads((HERE / "model_config.json").read_text())
    payload = json.loads((HERE / "links.json").read_text())
    links = payload["links"]
    specs = config["links"]
    name = config["name"]
    origins = {key: np.asarray(value["origin"]) for key, value in links.items()}
    motors = config["motors"]
    frames = {}
    for key, spec in specs.items():
        frame = np.eye(3)
        if "axis" in spec:
            axis = np.round(spec["axis"], 12)
            if "frame_x" in spec:
                frame = Rotation.align_vectors(
                    [axis, spec["frame_x"]],
                    [[0, 1, 0], [1, 0, 0]],
                    weights=[np.inf, 1],
                )[0].as_matrix()
            else:
                index = np.argmax(np.abs(axis))
                local_axis = np.eye(3)[index] * np.sign(axis[index])
                frame = Rotation.align_vectors([axis], [local_axis])[0].as_matrix()
        frames[key] = frame
    source_model = runpy.run_path(
        str(ROOT.parent / "Semi_MetalBrew_LV1/tools/model_data.py")
    )
    children = {key: [] for key in links}
    for key, spec in specs.items():
        if spec["parent"] is not None:
            children[spec["parent"]].append(key)
    robot = ET.Element("robot", name=name)
    extension = ET.SubElement(robot, "mujoco")
    ET.SubElement(extension, "compiler", discardvisual="false", fusestatic="false")
    ET.SubElement(robot, "link", name="world")
    joint = ET.SubElement(robot, "joint", name="world_to_base", type="fixed")
    ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="base_link")
    model = ET.Element("mujoco", model=name)
    ET.SubElement(
        model, "compiler", angle="radian", meshdir="meshes", autolimits="true"
    )
    ET.SubElement(
        model,
        "option",
        timestep="0.001",
        integrator="implicitfast",
        solver="Newton",
        iterations="100",
        tolerance="1e-10",
        gravity="0 0 -9.81",
    )
    default = ET.SubElement(model, "default")
    ET.SubElement(default, "joint", damping="0", frictionloss="0")
    ET.SubElement(default, "geom", density="0", condim="1", friction="1 0.005 0.0001")
    for cls, motor in motors.items():
        group = ET.SubElement(default, "default", {"class": cls})
        damping, friction = JOINT_DYNAMICS[cls]
        ET.SubElement(
            group,
            "joint",
            armature=str(motor["armature"]),
            damping=damping,
            frictionloss=friction,
        )
    asset = ET.SubElement(model, "asset")
    ET.SubElement(asset, "material", name="robot", rgba="0.72 0.74 0.78 1")
    world = ET.SubElement(model, "worldbody")
    bodies = {}
    tensors = {}

    def add_body(key, parent):
        spec = specs[key]
        data = links[key]
        parent_key = spec["parent"]
        parent_frame = frames[parent_key] if parent_key else np.eye(3)
        frame = frames[key]
        position = parent_frame.T @ (
            origins[key] - (origins[parent_key] if parent_key else 0)
        )
        orientation = Rotation.from_matrix(parent_frame.T @ frame)
        body = ET.SubElement(
            parent,
            "body",
            name=key,
            pos=fmt(position),
            quat=fmt(orientation.as_quat(scalar_first=True)),
        )
        bodies[key] = body
        tensor = frame.T @ np.asarray(data["inertia_com"]) @ frame
        tensors[key] = tensor
        moments, principal = source_model["principal_inertia"](tensor)
        center = fmt(frame.T @ data["com_link"])
        mass = str(data["mass"])
        diagonal = fmt(moments)
        ET.SubElement(
            body,
            "inertial",
            mass=mass,
            pos=center,
            quat=fmt(principal.as_quat(scalar_first=True)),
            diaginertia=diagonal,
        )
        link = ET.SubElement(robot, "link", name=key)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=center, rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=mass)
        ixx, iyy, izz = fmt(tensor.diagonal()).split()
        ixy, ixz, iyz = fmt([tensor[0, 1], tensor[0, 2], tensor[1, 2]]).split()
        ET.SubElement(
            inertial, "inertia", ixx=ixx, iyy=iyy, izz=izz, ixy=ixy, ixz=ixz, iyz=iyz
        )
        if parent_key:
            cls = spec["motor_class"]
            ET.SubElement(
                body,
                "joint",
                name=spec["joint"],
                type="hinge",
                axis=fmt(np.round(frame.T @ spec["axis"], 12)),
                range=fmt(spec["range"]),
                **{"class": cls},
            )
            joint = ET.SubElement(robot, "joint", name=spec["joint"], type="revolute")
            ET.SubElement(joint, "parent", link=parent_key)
            ET.SubElement(joint, "child", link=key)
            ET.SubElement(
                joint, "origin", xyz=fmt(position), rpy=fmt(orientation.as_euler("xyz"))
            )
            ET.SubElement(joint, "axis", xyz=fmt(np.round(frame.T @ spec["axis"], 12)))
            motor = motors[cls]
            ET.SubElement(
                joint,
                "limit",
                lower=str(spec["range"][0]),
                upper=str(spec["range"][1]),
                effort=str(motor["effort_limit"]),
                velocity=str(motor["peak_speed"]),
            )
            damping, friction = JOINT_DYNAMICS[cls]
            ET.SubElement(joint, "dynamics", damping=damping, friction=friction)
        contype, affinity = (
            (1, 2)
            if key == "base_link"
            else ((8, 18) if key.startswith("right_") else (16, 10))
        )
        filenames = data["mesh_files"]
        offsets = data.get("mesh_origins", [[0, 0, 0]] * len(filenames))
        for filename, offset in zip(filenames, offsets):
            position = fmt(frame.T @ offset)
            mesh_name = Path(filename).stem
            ET.SubElement(asset, "mesh", name=mesh_name, file=filename)
            geom = ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=mesh_name,
                quat=fmt(Rotation.from_matrix(frame.T).as_quat(scalar_first=True)),
                material="robot",
                contype=str(contype),
                conaffinity=str(affinity),
                group="0",
            )
            if np.any(offset):
                geom.set("pos", position)
            for tag in ("visual", "collision"):
                element = ET.SubElement(link, tag)
                ET.SubElement(
                    element,
                    "origin",
                    xyz=position,
                    rpy=fmt(Rotation.from_matrix(frame.T).as_euler("xyz")),
                )
                geometry = ET.SubElement(element, "geometry")
                ET.SubElement(geometry, "mesh", filename=f"meshes/{filename}")
                if tag == "visual":
                    material = ET.SubElement(element, "material", name="robot")
                    ET.SubElement(material, "color", rgba="0.72 0.74 0.78 1")
        for child in children[key]:
            add_body(child, body)

    add_body("base_link", world)
    custom = ET.SubElement(model, "custom")
    for side, mount in config["hand_mounts"].items():
        ET.SubElement(
            custom,
            "numeric",
            name=f"{side}_hand_mount",
            data=fmt(frames[mount["parent"]].T @ mount["position_m"]),
        )
    for camera_name, camera in config["cameras"].items():
        parent_frame = frames[camera["parent"]]
        position = parent_frame.T @ camera["position_m"]
        forward, left = np.asarray(camera["xyaxes"]).reshape(2, 3)
        rotation = Rotation.from_matrix(
            parent_frame.T @ np.column_stack((forward, left, np.cross(forward, left)))
        )
        frame = f"{camera_name}_link"
        camera_body = ET.SubElement(
            bodies[camera["parent"]],
            "body",
            name=frame,
            pos=fmt(position),
            quat=fmt(rotation.as_quat(scalar_first=True)),
        )
        ET.SubElement(
            camera_body,
            "camera",
            name=camera_name,
            xyaxes="0 -1 0 0 0 1",
            fovy=str(camera["fovy_deg"]),
            resolution=fmt(camera["resolution"]),
        )
        ET.SubElement(
            camera_body,
            "geom",
            name=f"{camera_name}_lens",
            type="cylinder",
            fromto="0 0 0 -0.006 0 0",
            size="0.005",
            rgba="0.06 0.08 0.10 1",
            contype="0",
            conaffinity="0",
            density="0",
            group="0",
        )
        link = ET.SubElement(robot, "link", name=frame)
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz="-0.003 0 0", rpy="0 1.570796326794897 0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "cylinder", radius="0.005", length="0.006")
        material = ET.SubElement(visual, "material", name="camera_lens")
        ET.SubElement(material, "color", rgba="0.06 0.08 0.10 1")
        joint = ET.SubElement(robot, "joint", name=f"{camera_name}_joint", type="fixed")
        ET.SubElement(joint, "parent", link=camera["parent"])
        ET.SubElement(joint, "child", link=frame)
        ET.SubElement(
            joint,
            "origin",
            xyz=fmt(position),
            rpy=fmt(rotation.as_euler("xyz")),
        )
        gazebo = ET.SubElement(robot, "gazebo", reference=frame)
        sensor = ET.SubElement(gazebo, "sensor", name=camera_name, type="camera")
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "30"
        settings = ET.SubElement(sensor, "camera")
        width, height = camera["resolution"]
        hfov = 2 * math.atan(
            math.tan(math.radians(camera["fovy_deg"]) / 2) * width / height
        )
        ET.SubElement(settings, "horizontal_fov").text = format(hfov, ".16g")
        image = ET.SubElement(settings, "image")
        for key, value in (
            ("width", str(width)),
            ("height", str(height)),
            ("format", "R8G8B8"),
        ):
            ET.SubElement(image, key).text = value
        clip = ET.SubElement(settings, "clip")
        ET.SubElement(clip, "near").text = "0.01"
        ET.SubElement(clip, "far").text = "100"
    actuators = ET.SubElement(model, "actuator")
    for key in bodies:
        spec = specs[key]
        if "motor_class" not in spec:
            continue
        motor = motors[spec["motor_class"]]
        effort = motor["effort_limit"]
        ET.SubElement(
            actuators,
            "position",
            name=spec["joint"],
            joint=spec["joint"],
            kp=str(motor["stiffness"]),
            kv=str(motor["damping"]),
            ctrlrange=fmt(spec["range"]),
            forcerange=fmt([-effort, effort]),
        )
    write_xml(ROOT / f"{name}.urdf", robot)
    write_xml(ROOT / f"{name}.xml", model)
    scene_path = ROOT / f"scene_{name}.xml"
    scene = ET.parse(scene_path).getroot()
    targets = {body.attrib["name"]: body for body in scene.findall("./worldbody/body")}
    for side, mount in config["hand_mounts"].items():
        position = origins[mount["parent"]] + mount["position_m"]
        targets[f"{side}_hand_target"].set("pos", fmt(position))
    write_xml(scene_path, scene)
    compiled = mujoco.MjModel.from_xml_path(str(ROOT / f"{name}.xml"))
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    inertia_error = 0.0
    for key, tensor in tensors.items():
        body_id = compiled.body(key).id
        orientation = np.zeros(9)
        mujoco.mju_quat2Mat(orientation, compiled.body_iquat[body_id])
        axes = orientation.reshape(3, 3)
        restored = axes @ np.diag(compiled.body_inertia[body_id]) @ axes.T
        inertia_error = max(inertia_error, float(np.max(np.abs(restored - tensor))))
    if inertia_error > 1e-10:
        raise ValueError(f"Compiled inertia differs from source: {inertia_error}")
    ledger = {
        "sources": {
            "step": "../S7总装.step",
            "materials": "../Semi_MetalBrew_LV1/tools/Semi_MetalBrew_LV1.json",
            "configuration": "tools/model_config.json",
            "links": "tools/links.json",
            "reference": "tools/reference_config.json",
        },
        "metadata": payload["metadata"],
        "link_frames": {
            key: {
                "rotation_from_cad_frame_rpy": Rotation.from_matrix(frame)
                .as_euler("xyz")
                .tolist()
            }
            for key, frame in frames.items()
        },
        "assumptions": config["assumptions"],
        "motors": motors,
        "symmetry": config["symmetry"],
        "links": specs,
        "mesh_simplification": {
            "method": "S7 正常导出手臂网格仅作刚性变换，不减面；保留原底座",
            "source_triangles": sum(
                link["source_triangles"] for link in links.values()
            ),
            "triangles": sum(link["triangles"] for link in links.values()),
            "stl_count": sum(len(link["mesh_files"]) for link in links.values()),
            "maximum_stl_bytes": max(
                link["maximum_stl_bytes"] for link in links.values()
            ),
            "total_stl_bytes": sum(link["stl_bytes"] for link in links.values()),
            "maximum_bbox_change_m": max(
                link["decimation_bbox_error_m"] for link in links.values()
            ),
        },
        "hand_mounts": config["hand_mounts"],
        "cameras": config["cameras"],
        "camera_mount": config["camera_mount"],
        "compiled": {
            "nq": compiled.nq,
            "nv": compiled.nv,
            "nu": compiled.nu,
            "nbody": compiled.nbody,
            "neq": compiled.neq,
            "ncam": compiled.ncam,
            "ncontact_at_zero": data.ncon,
            "mass_kg": float(compiled.body_mass.sum()),
            "minimum_inertia_eigenvalue": min(
                min(d["inertia_eigenvalues"]) for d in links.values()
            ),
            "maximum_bbox_error_m": max(d["bbox_max_error_m"] for d in links.values()),
            "maximum_compiled_inertia_error_kg_m2": inertia_error,
        },
        "validation_scope": "生成期间仅编译模型并还原完整惯量；完整复核的执行状态见 validation_report.json。",
    }
    (HERE / "design_ledger.json").write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(ledger["compiled"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
