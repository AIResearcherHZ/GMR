import hashlib
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT.parent / "Semi_MetalBrew_LV1"
sys.path.insert(0, str(SOURCE / "tools"))
spec = importlib.util.spec_from_file_location(
    "s7_validation", SOURCE / "tools/validate_generated.py"
)
assert spec is not None and spec.loader is not None
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
validation.__dict__.update(ROOT=ROOT, HERE=HERE, MODEL=ROOT.name)


def main():
    payload = json.loads((HERE / "links.json").read_text())
    reference = json.loads((HERE / "reference_links.json").read_text())
    config = json.loads((HERE / "model_config.json").read_text())
    reference_config = json.loads((HERE / "reference_config.json").read_text())
    source = json.loads((SOURCE / "tools/links.json").read_text())["links"]
    links = payload["links"]
    for value in links.values():
        value.setdefault("mesh_origins", [[0, 0, 0] for _ in value["mesh_files"]])
    base = links["base_link"]
    for field in ("mass", "com_link", "inertia_com", "origin", "mesh_files"):
        assert base[field] == reference["links"]["base_link"][field]
    assert config["motors"] == reference_config["motors"]
    for side in ("right", "left"):
        key = f"{side}_shoulder_pitch_link"
        assert config["links"][key]["axis"] == reference_config["links"][key]["axis"]
        assert (
            np.max(
                np.abs(
                    links[key]["origin"] - np.array(reference["links"][key]["origin"])
                )
            )
            < 1e-14
        )
    maximum_source_error = 0.0
    for key, value in links.items():
        assert config["links"][key].get("range") == reference_config["links"][key].get(
            "range"
        )
        if key != "base_link":
            rotation = np.array(value["s7_rigid_rotation"])
            offset = np.array(value["s7_local_translation"])
            expected = source[key]
            assert value["source_paths"] == expected["source_paths"]
            assert abs(value["mass"] - expected["mass"]) < 1e-12
            assert (
                np.max(
                    np.abs(
                        np.array(value["com_link"])
                        - rotation @ expected["com_link"]
                        - offset
                    )
                )
                < 1e-12
            )
            error = float(
                np.max(
                    np.abs(
                        np.array(value["inertia_com"])
                        - rotation @ expected["inertia_com"] @ rotation.T
                    )
                )
            )
            maximum_source_error = max(maximum_source_error, error)
    assert maximum_source_error < 1e-12
    name = ROOT.name
    scene_path = ROOT / f"scene_{name}.xml"
    assert ET.parse(scene_path).find(f"./include[@file='{name}.xml']") is not None
    urdf = ET.parse(ROOT / f"{name}.urdf").getroot()
    checks = validation.physical_checks(urdf, links)
    model = mujoco.MjModel.from_xml_path(str(ROOT / f"{name}.xml"))
    checks.update(validation.compiled_checks(model, urdf, links))
    checks.update(validation.independent_dynamics_checks(model, urdf))
    scene = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, data)
    assert data.ncon == 0
    assert model.ncam == 2 and model.nu == 14
    base_hash = hashlib.sha256((ROOT / "meshes/base_link.STL").read_bytes()).hexdigest()
    integrity = json.loads((HERE / "reference_integrity.json").read_text())
    assert base_hash == integrity["base_link_stl_sha256"]
    checks.update(
        maximum_s7_inertia_transform_error_kg_m2=maximum_source_error,
        base_mesh_sha256=base_hash,
        base_and_mount_preserved=True,
        scene_includes_model=True,
        zero_scene_contacts=data.ncon,
    )
    report = {
        "model": name,
        "status": "passed",
        "source_mass_kg": payload["metadata"]["source_mass_kg"],
        "generated_mass_kg": float(model.body_mass.sum()),
        "checks": checks,
        "dynamics": validation.dynamics_checks(model),
        "camera_count": model.ncam,
        "physical_links": len(links),
        "hardware_validated": False,
    }
    (ROOT / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
