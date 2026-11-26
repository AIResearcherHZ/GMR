import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from tools.mesh_tools import (
    ROOT,
    TARGET_FACES,
    reference_tool,
    stl_bytes,
)


def process_mesh(path, args, geometry):
    mesh = trimesh.load_mesh(path, process=True)
    cap = min(2_000_000, geometry.max_cells(1))
    feature = args.feature_mm / 1000
    pitch = geometry.choose_pitch(mesh, feature, args.pitch_mm / 1000, cap)
    radius = geometry.close_radius(pitch, feature)
    pad = max(geometry.VOX_PAD, radius + 2)
    while np.prod(np.ceil(mesh.extents / pitch + 2 * pad).astype(np.int64) + 1) > cap:
        pitch *= 1.05
        radius = geometry.close_radius(pitch, feature)
        pad = max(geometry.VOX_PAD, radius + 2)
    occupancy, origin = geometry.build_occupancy(mesh, pitch, pad)
    filled = geometry.defeature(occupancy, radius)
    com_before, inertia_before, volume_before = geometry.metrics_from_occ(
        occupancy, origin, pitch
    )
    com_after, inertia_after, volume_after = geometry.metrics_from_occ(
        filled, origin, pitch
    )
    result = geometry.occ_to_mesh(filled, origin, pitch, args.taubin_iter)
    result = geometry.decimate_mesh(result, args.decimate_faces)
    data = stl_bytes(result)
    shape_error = geometry.shape_hausdorff(result, mesh, geometry.HAUSDORFF_SAMPLES)
    metrics = {
        "name": path.stem,
        "feature_m": feature,
        "h": pitch,
        "r_vox": radius,
        "dvol": abs(volume_after - volume_before) / volume_before,
        "dcom": float(np.linalg.norm(com_after - com_before))
        / geometry.bbox_diag(mesh),
        "dcom_mm": float(np.linalg.norm(com_after - com_before)) * 1000,
        "di": geometry.principal_reldiff(inertia_after, inertia_before),
        "shape": shape_error,
        "sealed_warn": shape_error > geometry.KEEP_OPEN_MM / 2000,
        "genus_before": geometry.genus(mesh),
        "genus_after": geometry.genus(result),
        "faces_before": len(mesh.faces),
        "faces_after": len(result.faces),
        "wt_after": bool(result.is_watertight),
        "stl_bytes": len(data),
    }
    metrics["grade"], metrics["reason"] = geometry.grade(metrics)
    return data, metrics


def main():
    parser = argparse.ArgumentParser(
        description="双臂 STL 小孔脱敏，输出独立副本，每个 STL 小于 2 MB。"
    )
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "meshes")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--feature-mm", type=float, default=3.0)
    parser.add_argument("--pitch-mm", type=float, default=0.0)
    parser.add_argument("--res-max", type=int, default=384)
    parser.add_argument("--taubin-iter", type=int, default=12)
    parser.add_argument("--decimate-faces", type=int, default=TARGET_FACES)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--no-report", action="store_true", default=False)
    args = parser.parse_args()
    if (
        args.feature_mm <= 0
        or args.pitch_mm < 0
        or args.res_max < 2
        or args.taubin_iter < 0
        or not 0 < args.decimate_faces <= TARGET_FACES
    ):
        parser.error(
            "特征尺寸必须为正，体素尺寸和平滑次数不能为负，分辨率至少为 2，目标面数为 1–38000"
        )
    source = args.path.resolve()
    source_dir = source if source.is_dir() else source.parent
    files = (
        sorted(path for path in source.iterdir() if path.suffix.lower() == ".stl")
        if source.is_dir()
        else [source]
    )
    if not files:
        parser.error(f"未找到 STL: {source}")
    output = (args.out or source_dir.with_name(source_dir.name + "_desens")).resolve()
    if output == source_dir:
        parser.error("输出目录必须与源目录不同")
    geometry = reference_tool("desensitize_stl")
    geometry.VOX_RES_MAX = args.res_max
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
    pending = {path.name for path in files}
    selected = {path.name for path in files}
    report = {}
    for filename in sorted(pending):
        data, metrics = process_mesh(source_dir / filename, args, geometry)
        outputs = {filename: data} if filename in selected else {}
        for name, content in outputs.items():
            entry = {**metrics, "name": Path(name).stem}
            if name != filename:
                entry["source"] = filename
            report[name] = entry
            print(geometry.format_row(entry))
            if entry["grade"] != "HIGH":
                print(f"  {entry['reason']}")
            if not args.dry_run:
                (output / name).write_bytes(content)
    if not args.dry_run and not args.no_report:
        (output / "desensitize_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
    print(f"共 {len(report)} 个 STL，输出目录: {output}")


if __name__ == "__main__":
    main()
