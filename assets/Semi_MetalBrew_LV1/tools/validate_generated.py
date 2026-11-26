import hashlib
import json
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pinocchio as pin
import trimesh
from model_data import (
    GEOMETRY,
    HERE,
    M_ROB,
    MATERIALS,
    MAX_STL_BYTES,
    MODEL,
    NODES,
    ROOT,
    WRIST_PITCH_MASS_KG,
    apply_head_pitch_dynamics,
    dump,
    part_masses,
    to_robot,
)
from scipy.spatial.transform import Rotation


def tensor_from_urdf(node):
    fields = node.attrib
    xx, yy, zz, xy, xz, yz = [
        float(fields[key]) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    ]
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def forward_urdf(root, angles):
    model = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
    data = model.createData()
    q = pin.neutral(model)
    for name, angle in angles.items():
        joint = model.joints[model.getJointId(name)]
        q[joint.idx_q] = angle
    pin.framesForwardKinematics(model, data, q)
    return {
        frame.name: data.oMf[index].homogeneous.copy()
        for index, frame in enumerate(model.frames)
    }


def materials_checks(links):
    paths = [path for value in links.values() for path in value["source_paths"]]
    expected = {key for key, node in NODES.items() if node["own"]}
    assert len(paths) == len(set(paths)) and set(paths) == expected
    maximum_mass = maximum_com_difference = maximum_inertia = 0.0
    for name, value in links.items():
        paths = value["source_paths"]
        properties = [NODES[path]["own"] for path in paths]
        masses = part_masses(name, paths)
        centers = np.array(
            [to_robot(GEOMETRY[path]["com_mm"]) - value["origin"] for path in paths]
        )
        center = np.average(centers, axis=0, weights=masses)
        tensor = np.zeros((3, 3))
        for mass, position, part in zip(masses, centers, properties, strict=True):
            xx, yy, zz, xy, xz, yz = part["inertia_kg_m2"]
            part_tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            offset = position - center
            tensor += (mass / part["mass_kg"]) * (
                M_ROB @ part_tensor @ M_ROB.T
            ) + mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
        maximum_mass = max(maximum_mass, abs(float(masses.sum()) - value["mass"]))
        maximum_com_difference = max(
            maximum_com_difference, float(np.max(np.abs(center - value["com_link"])))
        )
        maximum_inertia = max(
            maximum_inertia, float(np.max(np.abs(tensor - value["inertia_com"])))
        )
    assert max(maximum_mass, maximum_inertia) < 1e-11
    return {
        "materials_sha256": hashlib.sha256(MATERIALS.read_bytes()).hexdigest(),
        "maximum_materials_mass_error_kg": maximum_mass,
        "maximum_materials_com_difference_m": maximum_com_difference,
        "maximum_materials_inertia_error_kg_m2": maximum_inertia,
    }


def physical_checks(root, links):
    ledger_frames = json.loads((HERE / "design_ledger.json").read_text())["link_frames"]
    frames = {
        key: Rotation.from_euler(
            "xyz", value["rotation_from_cad_frame_rpy"]
        ).as_matrix()
        for key, value in ledger_frames.items()
    }
    mass_error = com_error = inertia_error = bbox_error = 0.0
    minimum = float("inf")
    filenames = set()
    triangles = stl_bytes = maximum_stl_bytes = 0
    wrist_masses = {}
    surface_error = 0.0
    for key, value in links.items():
        link = root.find(f"link[@name='{key}']")
        inertial = link.find("inertial")
        frame = frames.get(key, np.eye(3))
        center = np.array(value["com_link"])
        if key == "head_pitch_link":
            apply_head_pitch_dynamics(value, frame)
        inertia_frame = (
            frame
            @ Rotation.from_euler(
                "xyz", np.fromstring(inertial.find("origin").get("rpy"), sep=" ")
            ).as_matrix()
        )
        tensor = np.asarray(value["inertia_com"])
        eigenvalues = np.linalg.eigvalsh(tensor)
        minimum = min(minimum, float(eigenvalues.min()))
        assert eigenvalues.min() > 0
        assert eigenvalues[-1] <= eigenvalues[:2].sum() + 1e-12
        mass_error = max(
            mass_error, abs(float(inertial.find("mass").get("value")) - value["mass"])
        )
        com_error = max(
            com_error,
            float(
                np.max(
                    np.abs(
                        frame
                        @ np.fromstring(inertial.find("origin").get("xyz"), sep=" ")
                        - value["com_link"]
                    )
                )
            ),
        )
        inertia_error = max(
            inertia_error,
            float(
                np.max(
                    np.abs(
                        inertia_frame
                        @ tensor_from_urdf(inertial.find("inertia"))
                        @ inertia_frame.T
                        - tensor
                    )
                )
            ),
        )
        (filename,) = value["mesh_files"]
        (offset,) = value["mesh_origins"]
        assert filename == f"{key}.STL"
        for kind in ("visual", "collision"):
            (mesh,) = link.findall(f"{kind}/geometry/mesh")
            assert mesh.get("filename") == f"meshes/{filename}"
        filenames.add(filename)
        path = ROOT / "meshes" / filename
        with path.open("rb") as stl:
            face_count = struct.unpack_from("<I", stl.read(84), 80)[0]
        size = path.stat().st_size
        assert face_count == value["triangles"] and size == 84 + 50 * face_count
        assert face_count > 0 and size < MAX_STL_BYTES
        maximum_stl_bytes = max(maximum_stl_bytes, size)
        triangles += face_count
        stl_bytes += size
        low, high = trimesh.load(path, process=False).bounds + offset
        surface_error = max(
            surface_error,
            value.get("mesh_reduction", {}).get("sampled_surface_error_m", 0.0),
        )
        if key.endswith("_wrist_pitch_link"):
            mass = float(inertial.find("mass").get("value"))
            assert mass == value["mass"] == WRIST_PITCH_MASS_KG
            wrist_masses[key] = mass
        assert np.all(center >= low - 1e-5) and np.all(center <= high + 1e-5)
        bbox_error = max(bbox_error, value.get("bbox_max_error_m", 0))
    assert len(root.findall("link")) == len(
        {link.get("name") for link in root.findall("link")}
    )
    assert filenames == {path.name for path in (ROOT / "meshes").glob("*.STL")}
    assert max(mass_error, com_error, inertia_error) < 1e-11
    assert len(wrist_masses) == 2
    return {
        "maximum_urdf_mass_error_kg": mass_error,
        "maximum_urdf_com_error_m": com_error,
        "maximum_urdf_inertia_error_kg_m2": inertia_error,
        "minimum_inertia_eigenvalue_kg_m2": minimum,
        "maximum_raw_step_mesh_bbox_error_m": bbox_error,
        "mesh_count": len(filenames),
        "mesh_triangles": triangles,
        "mesh_stl_bytes": stl_bytes,
        "maximum_stl_bytes": maximum_stl_bytes,
        "maximum_sampled_mesh_surface_error_m": surface_error,
        "wrist_pitch_masses_kg": wrist_masses,
    }


def compiled_checks(model, root, links):
    frames = json.loads((HERE / "design_ledger.json").read_text())["link_frames"]
    maximum = 0.0
    for key, value in links.items():
        body = model.body(key).id
        assert model.body_geomnum[body] == 1
        geom = model.body_geomadr[body]
        assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
        rotation = Rotation.from_quat(
            model.body_iquat[body], scalar_first=True
        ).as_matrix()
        frame = (
            Rotation.from_euler(
                "xyz", frames[key]["rotation_from_cad_frame_rpy"]
            ).as_matrix()
            if key in frames
            else np.eye(3)
        )
        rotation = frame @ rotation
        tensor = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
        maximum = max(maximum, float(np.max(np.abs(tensor - value["inertia_com"]))))
        assert abs(model.body_mass[body] - value["mass"]) < 1e-11
        assert np.max(np.abs(frame @ model.body_ipos[body] - value["com_link"])) < 1e-11
    assert maximum < 1e-10
    data = mujoco.MjData(model)
    fk_error = rotation_error = 0.0
    for phase in (0, 0.07, -0.13):
        mujoco.mj_resetData(model, data)
        angles = {}
        for joint in root.findall("joint"):
            if joint.get("type") == "revolute":
                name = joint.get("name")
                angle = phase
                data.qpos[model.joint(name).qposadr[0]] = angle
                angles[name] = angle
        mujoco.mj_forward(model, data)
        poses = forward_urdf(root, angles)
        for key in links:
            body = model.body(key).id
            fk_error = max(
                fk_error, float(np.max(np.abs(data.xpos[body] - poses[key][:3, 3])))
            )
            rotation_error = max(
                rotation_error,
                float(
                    np.max(np.abs(data.xmat[body].reshape(3, 3) - poses[key][:3, :3]))
                ),
            )
    assert max(fk_error, rotation_error) < 1e-10
    for actuator in range(model.nu):
        joint = model.actuator_trnid[actuator, 0]
        assert (
            np.max(np.abs(model.actuator_ctrlrange[actuator] - model.jnt_range[joint]))
            < 1e-10
        )
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    residual = float(np.max(np.abs(data.efc_pos[equality]))) if equality.any() else 0.0
    jacobian = np.asarray(data.efc_J).reshape(data.nefc, model.nv)[equality]
    singular = (
        np.linalg.svd(jacobian, compute_uv=False) if equality.any() else np.array([])
    )
    assert residual < 1e-10
    return {
        "maximum_mjcf_inertia_error_kg_m2": maximum,
        "maximum_urdf_mjcf_fk_position_error_m": fk_error,
        "maximum_urdf_mjcf_fk_rotation_error": rotation_error,
        "zero_equality_residual_m": residual,
        "equality_jacobian_rank": int(np.sum(singular > 1e-8)),
        "equality_singular_values": singular.tolist(),
    }


def independent_dynamics_checks(model, root):
    independent = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
    pin_data = independent.createData()
    pin_q = pin.neutral(independent)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    center = pin.centerOfMass(independent, pin_data, pin_q)
    moving_mass = pin.computeTotalMass(independent)
    fixed = independent.inertias[0]
    center = (center * moving_mass + fixed.mass * fixed.lever) / (
        moving_mass + fixed.mass
    )
    center_error = float(np.max(np.abs(center - data.subtree_com[0])))
    mass_error = abs(
        float(sum(value.mass for value in independent.inertias)) - model.body_mass.sum()
    )
    gravity = pin.computeGeneralizedGravity(independent, pin_data, pin_q)
    matrix = pin.crba(independent, pin_data, pin_q)
    mj_matrix = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mj_matrix)
    selection = []
    for identifier in range(model.njnt):
        name = model.joint(identifier).name
        if model.jnt_type[identifier] == mujoco.mjtJoint.mjJNT_BALL:
            selection.extend(
                independent.joints[independent.getJointId(f"{name}_{axis}")].idx_v
                for axis in "xyz"
            )
        else:
            selection.append(independent.joints[independent.getJointId(name)].idx_v)
    gravity_error = float(np.max(np.abs(gravity[selection] - data.qfrc_bias)))
    matrix_error = float(
        np.max(
            np.abs(
                matrix[np.ix_(selection, selection)]
                - (mj_matrix - np.diag(model.dof_armature))
            )
        )
    )
    assert max(center_error, mass_error, gravity_error, matrix_error) < 1e-9, (
        center_error,
        mass_error,
        gravity_error,
        matrix_error,
    )
    return {
        "independent_urdf_loader": f"Pinocchio {pin.__version__}",
        "maximum_pinocchio_com_error_m": center_error,
        "maximum_pinocchio_mass_error_kg": mass_error,
        "maximum_pinocchio_gravity_error_nm": gravity_error,
        "maximum_pinocchio_mass_matrix_error": matrix_error,
    }


def frame_checks(model, root, links):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    baseline = data.xmat.copy()
    maximum_camera_error = 0.0
    ledger = json.loads((HERE / "design_ledger.json").read_text())
    urdf_poses = forward_urdf(root, {})
    for name, camera in ledger["cameras"].items():
        identifier = model.camera(name).id
        optical = -data.cam_xmat[identifier].reshape(3, 3)[:, 2]
        expected = np.asarray(camera["forward_robot"])
        maximum_camera_error = max(
            maximum_camera_error, float(np.max(np.abs(optical - expected)))
        )
        assert np.max(np.abs(urdf_poses[f"{name}_link"][:3, 0] - optical)) < 1e-10
        assert np.array_equal(model.cam_resolution[identifier], camera["resolution"])
        assert abs(model.cam_fovy[identifier] - float(camera["fovy"])) < 1e-10
    dependency = {}
    for identifier in range(model.njnt):
        if model.jnt_type[identifier] == mujoco.mjtJoint.mjJNT_HINGE:
            mujoco.mj_resetData(model, data)
            data.qpos[model.jnt_qposadr[identifier]] = 0.02
            mujoco.mj_forward(model, data)
            owner = model.jnt_bodyid[identifier]
            changed = []
            for key in links:
                body = model.body(key).id
                ancestor = body
                while ancestor not in (0, owner):
                    ancestor = model.body_parentid[ancestor]
                expected = ancestor == owner
                actual = bool(np.max(np.abs(data.xmat[body] - baseline[body])) > 1e-6)
                assert actual == expected
                if actual:
                    changed.append(key)
            dependency[model.joint(identifier).name] = changed
    assert maximum_camera_error < 1e-10
    return {
        "maximum_camera_axis_error": maximum_camera_error,
        "joint_body_dependency": dependency,
    }


def dynamics_checks(model):
    data = mujoco.MjData(model)
    peak_residual = peak_speed = 0.0
    peak_contacts = 0
    contact_pairs = set()
    target = np.zeros(model.nu)
    histories = []
    for amplitude in (0.03, 0.15, 0.0):
        for step in range(750):
            ramp = min(1.0, (step + 1) / 250)
            data.ctrl[:] = target + (amplitude - target) * ramp
            mujoco.mj_step(model, data)
            equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            if equality.any():
                peak_residual = max(
                    peak_residual, float(np.max(np.abs(data.efc_pos[equality])))
                )
            peak_contacts = max(peak_contacts, data.ncon)
            for contact in data.contact[: data.ncon]:
                contact_pairs.add(
                    (
                        model.body(model.geom_bodyid[contact.geom1]).name,
                        model.body(model.geom_bodyid[contact.geom2]).name,
                    )
                )
            peak_speed = max(peak_speed, float(np.max(np.abs(data.qvel))))
        target[:] = amplitude
        positions = np.array(
            [
                data.qpos[model.jnt_qposadr[joint]]
                for joint in model.actuator_trnid[:, 0]
            ]
        )
        histories.append(
            {
                "target_rad": amplitude,
                "maximum_position_error_rad": float(
                    np.max(np.abs(positions - amplitude))
                ),
            }
        )
    warnings = {
        mujoco.mjtWarning(index).name: int(warning.number)
        for index, warning in enumerate(data.warning)
        if warning.number
    }
    assert (
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and not warnings
    )
    assert peak_residual < 0.002
    return {
        "duration_s": 2250 * model.opt.timestep,
        "peak_equality_residual_m": peak_residual,
        "peak_joint_speed_rad_s": peak_speed,
        "peak_contact_count": peak_contacts,
        "contact_pairs": sorted(contact_pairs),
        "tracking": histories,
        "warnings": warnings,
        "gains_policy": "保留参考电机参数，位置误差包含重力负载及闭链传动影响",
    }


def main():
    payload = json.loads((HERE / "links.json").read_text())
    links = payload["links"]
    urdf = ET.parse(ROOT / f"{MODEL}.urdf").getroot()
    checks = materials_checks(links)
    checks.update(physical_checks(urdf, links))
    entries = {}
    for suffix in (".xml", "_chassis.xml"):
        for prefix in ("", "scene_"):
            filename = f"{prefix}{MODEL}{suffix}"
            model = mujoco.MjModel.from_xml_path(str(ROOT / filename))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            entries[filename] = {
                "nq": model.nq,
                "nv": model.nv,
                "nu": model.nu,
                "neq": model.neq,
                "mass_kg": float(model.body_mass.sum()),
                "ncam": model.ncam,
                "ncontact_zero": data.ncon,
            }
    model = mujoco.MjModel.from_xml_path(str(ROOT / f"{MODEL}.xml"))
    checks.update(compiled_checks(model, urdf, links))
    checks.update(frame_checks(model, urdf, links))
    checks.update(independent_dynamics_checks(model, urdf))
    source_mass = payload["metadata"]["source_mass_kg"]
    assert (
        abs(model.body_mass.sum() - sum(value["mass"] for value in links.values()))
        < 1e-10
    )
    report = {
        "model": MODEL,
        "status": "passed",
        "material_coverage": f"{payload['metadata']['fusion_hits']}/{payload['metadata']['fusion_total']}",
        "geometry_only_paths": payload["metadata"]["geometry_only_paths"],
        "source_mass_kg": source_mass,
        "physical_links": len(links),
        "entries": entries,
        "checks": checks,
        "dynamics": dynamics_checks(model),
        "camera_calibration": "CAD 支架安装面估计，未进行实物光学标定",
        "hardware_validated": False,
    }
    assert not report["geometry_only_paths"]
    ledger = json.loads((HERE / "design_ledger.json").read_text())
    ledger.update(
        checks_executed=True,
        tests_executed=True,
    )
    dump(HERE / "design_ledger.json", ledger)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
