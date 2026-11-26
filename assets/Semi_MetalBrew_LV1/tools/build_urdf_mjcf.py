import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from model_data import (
    AXES,
    AXIS_SOURCES,
    CLOSED_CHAIN,
    HERE,
    LOOPS,
    MATERIALS,
    MODEL,
    ORIGINS_CAD,
    ROOT,
    STEP,
    apply_head_pitch_dynamics,
    body_tree,
    dump,
    fmt,
    joint_frames,
    model_links,
    principal_inertia,
    sensor_frames,
    source_links,
)
from scipy.spatial.transform import Rotation

MOTOR_LIMITS = {
    "arm_motor": (45.0, 27.227136331111538),
    "waist_motor": (97.0, 12.042771838760872),
    "torso_motor": (194.0, 12.042771838760872),
    "wrist_motor": (12.5, 47.12388980384689),
    "closed_chain_waist_motor": (0.0, 12.042771838760872),
}


def save_xml(path, root):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def collision_attributes(link):
    prefix = link.split("_", 1)[0]
    contype, conaffinity = {
        "base": (1, 2),
        "waist": (4, 2),
        "right": (8, 50),
        "left": (16, 42),
        "head": (32, 26),
    }[prefix]
    if link == "waist_pitch_link":
        conaffinity |= 8 | 16
    return {
        "contype": str(contype),
        "conaffinity": str(conaffinity),
        "group": "0",
    }


def main():
    payload = json.loads((HERE / "links.json").read_text(encoding="utf-8"))
    links = payload["links"]
    canonical = source_links()
    expected = model_links(canonical)
    for key, value in links.items():
        offset = np.array(value["origin"]) - np.array(expected[key]["origin"])
        value["mesh_origins"] = [
            (np.array(point) + offset).tolist() for point in value["mesh_origins"]
        ]
        for field in (
            "origin",
            "origin_cad_mm",
            "mass",
            "com_link",
            "inertia_com",
            "inertia_eigenvalues",
            "nparts",
            "source_paths",
        ):
            value[field] = expected[key][field]
    payload["metadata"].update(
        source_mass_kg=canonical["metadata"]["source_mass_kg"],
        generated_mass_kg=sum(value["mass"] for value in links.values()),
        part_com_source=canonical["metadata"]["part_com_source"],
        wrist_pitch_mass_kg=canonical["metadata"]["wrist_pitch_mass_kg"],
        materials_sha256=hashlib.sha256(MATERIALS.read_bytes()).hexdigest(),
        waist_representation="closed_chain"
        if CLOSED_CHAIN
        else "serial_simplification",
    )
    dump(HERE / "links.json", payload)
    tree = body_tree()
    frames = joint_frames(tree)
    apply_head_pitch_dynamics(links["head_pitch_link"], frames["head_pitch_link"])
    cameras, hand_mounts = sensor_frames()
    camera_mounts = {}
    reference_path = ROOT / f"{MODEL}.xml"
    reference = ET.parse(reference_path).getroot()
    joint_refs = {
        node.get("name"): node for node in reference.findall(".//worldbody//joint")
    }
    actuator_refs = {
        node.get("joint"): node for node in reference.findall("actuator/*")
    }
    root = ET.Element("mujoco", model=MODEL)
    ET.SubElement(
        root, "compiler", angle="radian", meshdir="meshes/", autolimits="true"
    )
    root.append(copy.deepcopy(reference.findall("option")[0]))
    defaults = copy.deepcopy(reference.findall("default")[0])
    root.append(defaults)
    asset = ET.SubElement(root, "asset")
    for link in links.values():
        for filename in link["mesh_files"]:
            ET.SubElement(
                asset, "mesh", name=filename.removesuffix(".STL"), file=filename
            )
    world = ET.SubElement(root, "worldbody")
    bodies = {}
    inertials = {}
    joint_specs = {}
    for name, (parent, motor_class) in tree.items():
        data = links[name]
        parent_frame = frames[parent] if parent else np.eye(3)
        frame = frames[name]
        position = parent_frame.T @ (
            np.array(data["origin"])
            - (np.array(links[parent]["origin"]) if parent else 0.0)
        )
        orientation = Rotation.from_matrix(parent_frame.T @ frame).as_quat(
            scalar_first=True
        )
        body = ET.SubElement(
            bodies[parent] if parent else world,
            "body",
            name=name,
            pos=fmt(position),
            quat=fmt(orientation),
        )
        bodies[name] = body
        tensor = frame.T @ data["inertia_com"] @ frame
        moments, principal = principal_inertia(tensor)
        center = fmt(frame.T @ data["com_link"])
        mass = fmt(data["mass"])
        diagonal = fmt(moments)
        inertials[name] = (center, mass, tensor)
        ET.SubElement(
            body,
            "inertial",
            pos=center,
            mass=mass,
            quat=fmt(principal.as_quat(scalar_first=True)),
            diaginertia=diagonal,
        )
        if parent:
            joint_name = name.removesuffix("_link") + "_joint"
            attributes = dict(joint_refs[joint_name].attrib)
            attributes.update(name=joint_name, **{"class": motor_class})
            if motor_class == "passive_joint":
                attributes.update(type="ball", limited="false")
            else:
                attributes.update(
                    type="hinge",
                    axis=fmt(np.round(frame.T @ AXES[name], 12)),
                    range=joint_refs[joint_name].attrib["range"],
                )
            if joint_name in actuator_refs:
                joint_range = np.fromstring(attributes["range"], sep=" ")
                control_range = np.fromstring(
                    actuator_refs[joint_name].attrib["ctrlrange"], sep=" "
                )
                limits = [
                    max(joint_range[0], control_range[0]),
                    min(joint_range[1], control_range[1]),
                ]
                attributes["range"] = fmt(limits)
                actuator_refs[joint_name].set("ctrlrange", fmt(limits))
            ET.SubElement(body, "joint", attributes)
            joint_specs[name] = attributes
        mesh_quat = fmt(Rotation.from_matrix(frame.T).as_quat(scalar_first=True))
        for filename, offset in zip(data["mesh_files"], data["mesh_origins"]):
            geom = {
                "type": "mesh",
                "mesh": filename.removesuffix(".STL"),
                "pos": fmt(frame.T @ offset),
                "quat": mesh_quat,
            }
            ET.SubElement(body, "geom", geom | collision_attributes(name))
    custom = ET.SubElement(root, "custom")
    for side, mount in hand_mounts.items():
        ET.SubElement(
            custom,
            "numeric",
            name=f"{side}_hand_mount",
            data=fmt(frames[mount["parent"]].T @ mount["pos"]),
        )
    for name, frame in cameras.items():
        parent_rotation = frames[frame["parent"]].T
        forward, left = frame["forward_robot"], frame["left_robot"]
        rotation = Rotation.from_matrix(
            parent_rotation @ np.column_stack((forward, left, np.cross(forward, left)))
        )
        position = parent_rotation @ frame["pos"]
        camera_mounts[name] = position, rotation
        mount = ET.SubElement(
            bodies[frame["parent"]],
            "body",
            name=f"{name}_link",
            pos=fmt(position),
            quat=fmt(rotation.as_quat(scalar_first=True)),
        )
        ET.SubElement(
            mount,
            "camera",
            name=name,
            xyaxes="0 -1 0 0 0 1",
            fovy=frame["fovy"],
            resolution=fmt(frame["resolution"]),
        )
        ET.SubElement(
            mount,
            "geom",
            name=f"{name}_lens",
            type="cylinder",
            fromto="0 0 0 -0.006 0 0",
            size="0.005",
            rgba="0.06 0.08 0.10 1",
            contype="0",
            conaffinity="0",
            density="0",
            group="0",
        )
    loops = LOOPS if CLOSED_CHAIN else []
    if loops:
        equality = ET.SubElement(root, "equality")
        for loop in loops:
            ET.SubElement(
                equality,
                "connect",
                name=loop["name"],
                body1=loop["body1"],
                body2=loop["body2"],
                anchor=fmt(frames[loop["body1"]].T @ loop["anchor_body1_m"]),
                solref="0.01 2",
                solimp="0.95 0.999 0.001 0.5 2",
            )
    actuators = ET.SubElement(root, "actuator")
    for name in tree:
        joint_name = name.removesuffix("_link") + "_joint"
        if joint_name in actuator_refs:
            actuators.append(copy.deepcopy(actuator_refs[joint_name]))
    urdf, ball_joints = make_urdf(
        links,
        tree,
        joint_specs,
        defaults,
        cameras,
        frames,
        inertials,
        camera_mounts,
    )
    save_xml(ROOT / f"{MODEL}.xml", root)
    save_xml(ROOT / f"{MODEL}.urdf", urdf)
    make_scenes(root, reference, links, hand_mounts)
    pending = sorted(
        {
            f"meshes/{filename}"
            for data in payload["links"].values()
            for filename in data["mesh_files"]
            if not (ROOT / "meshes" / filename).is_file()
        }
    )
    dump(
        HERE / "design_ledger.json",
        {
            "robot": MODEL,
            "geometry_source": str(STEP.relative_to(ROOT.parent)),
            "dynamics_source": str(MATERIALS.relative_to(ROOT)),
            "reference": reference_path.name,
            "source_metadata": {
                **payload["metadata"],
                "generated_mass_kg": sum(value["mass"] for value in links.values()),
            },
            "waist_representation": "closed_chain"
            if CLOSED_CHAIN
            else "serial_simplification",
            "kinematic_order": {
                "waist": "yaw_roll_pitch",
                "head": "yaw_pitch",
                "wrist": "roll_yaw_pitch",
            },
            "link_frames": {
                name: {
                    "rotation_from_cad_frame_rpy": Rotation.from_matrix(frame)
                    .as_euler("xyz")
                    .tolist()
                }
                for name, frame in frames.items()
            },
            "joint_sources": AXIS_SOURCES,
            "joint_origins_cad_mm": {
                name: value.tolist() for name, value in ORIGINS_CAD.items()
            },
            "joint_axes_robot": {name: value.tolist() for name, value in AXES.items()},
            "joints": {
                spec["name"]: {"parent": tree[name][0], "child": name, "mjcf": spec}
                for name, spec in joint_specs.items()
            },
            "links": links,
            "cameras": cameras,
            "hand_mounts": hand_mounts,
            "closed_loops": loops,
            "urdf_ball_joints": ball_joints,
            "urdf_closure_enforced": False,
            "reference_parameter_policy": "电机动态参数及关节限位沿用对应串联或闭链参考文件；S7 CAD 几何不构成真机参数标定。",
            "mesh_export_complete": not pending,
            "pending_meshes": pending,
            "checks_executed": False,
            "tests_executed": False,
            "hardware_validated": False,
        },
    )
    print(
        f"{MODEL}: {len(links)} links, {len(actuators)} actuators, {len(loops)} loops, {len(pending)} pending meshes"
    )


def make_urdf(
    links, tree, joint_specs, defaults, cameras, frames, inertials, camera_mounts
):
    root = ET.Element("robot", name=MODEL)
    compiler = ET.SubElement(root, "mujoco")
    ET.SubElement(
        compiler,
        "compiler",
        meshdir=".",
        discardvisual="false",
        strippath="false",
        fusestatic="false",
    )
    ET.SubElement(root, "link", name="world")
    fixed_joint(root, "world_to_base", "world", "base_link", [0, 0, 0])
    ball_joints = {}
    for name, (parent, motor_class) in tree.items():
        data = links[name]
        link = ET.SubElement(root, "link", name=name)
        frame = frames[name]
        inertial = ET.SubElement(link, "inertial")
        center, mass, tensor = inertials[name]
        ET.SubElement(inertial, "origin", xyz=center, rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=mass)
        ixx, iyy, izz = fmt(tensor.diagonal()).split()
        ixy, ixz, iyz = fmt([tensor[0, 1], tensor[0, 2], tensor[1, 2]]).split()
        ET.SubElement(
            inertial, "inertia", ixx=ixx, iyy=iyy, izz=izz, ixy=ixy, ixz=ixz, iyz=iyz
        )
        for filename, offset in zip(data["mesh_files"], data["mesh_origins"]):
            for kind in ("visual", "collision"):
                shape = ET.SubElement(link, kind)
                ET.SubElement(
                    shape,
                    "origin",
                    xyz=fmt(frame.T @ offset),
                    rpy=fmt(Rotation.from_matrix(frame.T).as_euler("xyz")),
                )
                geometry = ET.SubElement(shape, "geometry")
                ET.SubElement(geometry, "mesh", filename=f"meshes/{filename}")
        if parent is None:
            continue
        spec = joint_specs[name]
        position = frames[parent].T @ (
            np.array(data["origin"]) - np.array(links[parent]["origin"])
        )
        orientation = fmt(
            Rotation.from_matrix(frames[parent].T @ frame).as_euler("xyz")
        )
        if spec["type"] == "ball":
            ball_joints[spec["name"]] = []
            for index, axis in enumerate(np.eye(3)):
                child = name if index == 2 else f"{name}_ball_{index}"
                if index < 2:
                    ET.SubElement(root, "link", name=child)
                joint_name = f"{spec['name']}_{'xyz'[index]}"
                joint = ET.SubElement(root, "joint", name=joint_name, type="continuous")
                ET.SubElement(
                    joint,
                    "origin",
                    xyz=fmt(position if index == 0 else [0, 0, 0]),
                    rpy=orientation if index == 0 else "0 0 0",
                )
                ET.SubElement(joint, "parent", link=parent)
                ET.SubElement(joint, "child", link=child)
                ET.SubElement(joint, "axis", xyz=fmt(axis))
                ET.SubElement(joint, "limit", effort="0", velocity="0")
                ET.SubElement(joint, "dynamics", damping="0.01", friction="0.1")
                ball_joints[spec["name"]].append(joint_name)
                parent = child
            continue
        joint = ET.SubElement(root, "joint", name=spec["name"], type="revolute")
        ET.SubElement(joint, "origin", xyz=fmt(position), rpy=orientation)
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "axis", xyz=spec["axis"])
        lower, upper = spec["range"].split()
        effort, speed = MOTOR_LIMITS[motor_class]
        if not CLOSED_CHAIN and name in ("waist_pitch_link", "waist_roll_link"):
            effort = 194.0
        ET.SubElement(
            joint,
            "limit",
            lower=lower,
            upper=upper,
            effort=fmt(effort),
            velocity=fmt(speed),
        )
        motor_defaults = defaults.find(f"default[@class='{motor_class}']/joint")
        dynamics = {
            "damping": spec.get("damping", motor_defaults.get("damping", "0")),
            "friction": spec.get(
                "frictionloss", motor_defaults.get("frictionloss", "0")
            ),
        }
        ET.SubElement(joint, "dynamics", dynamics)
    for name, frame in cameras.items():
        mount = f"{name}_link"
        link = ET.SubElement(root, "link", name=mount)
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", xyz="-0.003 0 0", rpy="0 1.570796326794897 0")
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(geometry, "cylinder", radius="0.005", length="0.006")
        material = ET.SubElement(visual, "material", name="camera_lens")
        ET.SubElement(material, "color", rgba="0.06 0.08 0.10 1")
        position, rotation = camera_mounts[name]
        fixed_joint(
            root,
            f"{name}_fixed",
            frame["parent"],
            mount,
            position,
            fmt(rotation.as_euler("xyz")),
        )
        gaze = ET.SubElement(root, "gazebo", reference=mount)
        sensor = ET.SubElement(gaze, "sensor", name=name, type="camera")
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "30"
        camera = ET.SubElement(sensor, "camera")
        width, height = frame["resolution"]
        hfov = 2 * math.atan(
            math.tan(math.radians(float(frame["fovy"])) / 2) * width / height
        )
        ET.SubElement(camera, "horizontal_fov").text = fmt(hfov)
        image = ET.SubElement(camera, "image")
        for key, value in (
            ("width", str(width)),
            ("height", str(height)),
            ("format", "R8G8B8"),
        ):
            ET.SubElement(image, key).text = value
        clip = ET.SubElement(camera, "clip")
        ET.SubElement(clip, "near").text = "0.01"
        ET.SubElement(clip, "far").text = "100"
    return root, ball_joints


def fixed_joint(root, name, parent, child, position, rpy="0 0 0"):
    joint = ET.SubElement(root, "joint", name=name, type="fixed")
    ET.SubElement(joint, "origin", xyz=fmt(position), rpy=rpy)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)


def make_scenes(robot, previous_robot, links, hand_mounts):
    path = ROOT / f"{MODEL}_chassis.xml"
    chassis = ET.parse(path).getroot()
    defaults = chassis.findall("default")[0]
    defaults.remove(defaults.findall("default[@class='lv1_robot']")[0])
    robot_defaults = copy.deepcopy(robot.findall("default")[0])
    robot_defaults.set("class", "lv1_robot")
    defaults.append(robot_defaults)
    (mount,) = chassis.findall(".//body[@name='lift_carriage']/frame")
    mount.remove(mount.findall("body[@name='base_link']")[0])
    body = copy.deepcopy(robot.findall("worldbody/body")[0])
    body.set("childclass", "lv1_robot")
    mount.append(body)
    for tag in ("asset", "equality", "actuator", "custom"):
        old_names = {
            element.get("name") for element in previous_robot.findall(f"{tag}/*")
        }
        section = chassis.find(tag)
        if section is not None:
            for element in list(section):
                if element.get("name") in old_names:
                    section.remove(element)
        generated = robot.find(tag)
        if generated is not None:
            if section is None:
                section = ET.SubElement(chassis, tag)
            section.extend(copy.deepcopy(generated))
    save_xml(path, chassis)
    for suffix in ("", "_chassis"):
        scene = ET.parse(ROOT / f"scene_{MODEL}{suffix}.xml").getroot()
        scene.set("model", f"{MODEL}{suffix}_scene")
        scene.findall("include")[0].set("file", f"{MODEL}{suffix}.xml")
        for side, frame in hand_mounts.items():
            position = np.array(links[frame["parent"]]["origin"]) + np.array(
                frame["pos"]
            )
            position[2] += 0.42 if suffix else 0.0
            scene.findall(f"worldbody/body[@name='{side}_hand_target']")[0].set(
                "pos", fmt(position)
            )
        save_xml(ROOT / f"scene_{MODEL}{suffix}.xml", scene)


if __name__ == "__main__":
    main()
