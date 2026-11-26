import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import psutil
import trimesh
from gpytoolbox import fast_winding_number
from scipy.spatial.transform import Rotation

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent

warnings.filterwarnings("ignore")

VOX_PAD = 4
VOX_MIN_PER_THIN = 40
VOX_RES_MAX = 320
VOX_CONV_TOL = 0.01
VOX_ROT_RAD = 0.026179938779914945
VOX_VOL_TOL = 0.10
CROSS_COM_TOL = 0.01
CROSS_I_TOL = 0.02
TWIN_VOL_TOL = 0.03
TWIN_I_TOL = 0.05
TWIN_FACE_RATIO = 2.0


def cpu_count():
    return os.cpu_count() or 1


def physical_cores():
    return psutil.cpu_count(logical=False) or max(1, cpu_count() // 2)


def available_memory():
    return int(psutil.virtual_memory().available)


def plan_workers(n_items):
    return max(1, min(physical_cores(), n_items))


def max_cells(workers):
    return max(2_000_000, int(available_memory() * 0.4 / workers / 32))


def bbox_diag(mesh):
    return float(np.linalg.norm(mesh.extents))


def principal_reldiff(ia, ib, ma=1.0, mb=1.0):
    ea = np.linalg.eigvalsh(ia) / ma
    eb = np.linalg.eigvalsh(ib) / mb
    return float(np.max(np.abs(ea - eb) / np.maximum(np.abs(eb), 1e-18)))


def analytic_inertia(mesh, mass):
    md = mesh.copy()
    if md.volume < 0:
        md.invert()
    md.density = mass / md.volume
    return np.asarray(md.center_mass), np.asarray(md.moment_inertia)


def repair_watertight(mesh):
    md = mesh.copy()
    md.merge_vertices()
    trimesh.repair.fill_holes(md)
    md.update_faces(md.nondegenerate_faces())
    md.update_faces(md.unique_faces())
    md.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(md)
    if md.volume < 0:
        md.invert()
    return md


def grid_centers(origin, h, n):
    nx, ny, nz = (int(v) for v in n)
    ax = origin[0] + (np.arange(nx) + 0.5) * h[0]
    ay = origin[1] + (np.arange(ny) + 0.5) * h[1]
    az = origin[2] + (np.arange(nz) + 0.5) * h[2]
    Q = np.zeros((nx * ny * nz, 3), dtype=np.float64)
    Q[:, 0] = np.repeat(ax, ny * nz)
    Q[:, 1] = np.tile(np.repeat(ay, nz), nx)
    Q[:, 2] = np.tile(az, nx * ny)
    return Q


def voxel_inertia_at_h(V, F, lo, hi, h, mass):
    origin = lo - VOX_PAD * h
    n = np.ceil((hi + VOX_PAD * h - origin) / h).astype(int) + 1
    Q = grid_centers(origin, h, n)
    w = fast_winding_number(Q, V, F)
    inside = np.rint(w) >= 1
    n_in = int(inside.sum())
    if n_in == 0:
        return None
    P = Q[inside]
    del Q, w
    com = P.mean(axis=0)
    d = P - com
    mv = mass / n_in
    ixx = mv * np.sum(d[:, 1] ** 2 + d[:, 2] ** 2)
    iyy = mv * np.sum(d[:, 0] ** 2 + d[:, 2] ** 2)
    izz = mv * np.sum(d[:, 0] ** 2 + d[:, 1] ** 2)
    ixy = -mv * np.sum(d[:, 0] * d[:, 1])
    ixz = -mv * np.sum(d[:, 0] * d[:, 2])
    iyz = -mv * np.sum(d[:, 1] * d[:, 2])
    sx = mass * (h[1] ** 2 + h[2] ** 2) / 12.0
    sy = mass * (h[0] ** 2 + h[2] ** 2) / 12.0
    sz = mass * (h[0] ** 2 + h[1] ** 2) / 12.0
    inertia = np.array(
        [[ixx + sx, ixy, ixz], [ixy, iyy + sy, iyz], [ixz, iyz, izz + sz]]
    )
    return com, inertia, n_in * float(np.prod(h))


def voxel_inertia(mesh, mass, cap):
    rot = Rotation.from_euler("xyz", [VOX_ROT_RAD] * 3).as_matrix()
    V = np.asarray(mesh.vertices, dtype=np.float64) @ rot.T
    F = np.asarray(mesh.faces, dtype=np.int32)
    lo, hi = V.min(axis=0), V.max(axis=0)
    ext = hi - lo
    thin = max(float(ext.min()), 1e-9)
    res = np.clip(np.ceil(ext / (thin / VOX_MIN_PER_THIN)), 1, VOX_RES_MAX).astype(int)
    last, prev, conv = None, None, float("inf")
    for _ in range(3):
        if int(np.prod(res)) > cap:
            res = np.maximum((res * (cap / np.prod(res)) ** (1 / 3)).astype(int), 1)
        out = voxel_inertia_at_h(V, F, lo, hi, ext / res, mass)
        if out is None:
            return None
        com_r, inertia_r, vol = out
        eig = np.linalg.eigvalsh(inertia_r)
        last = (com_r, inertia_r, vol)
        if prev is not None:
            conv = float(np.max(np.abs(eig - prev) / np.maximum(eig, 1e-18)))
            if conv < VOX_CONV_TOL:
                break
        prev = eig
        nxt = np.clip(res * 2, 1, VOX_RES_MAX).astype(int)
        if np.array_equal(nxt, res):
            break
        res = nxt
    com_r, inertia_r, vol = last
    return rot.T @ com_r, rot.T @ inertia_r @ rot, conv, vol


def compute_inertia_from_mesh(mesh, mass, cap):
    diag = {"conv": None, "cross_com": None, "cross_i": None}
    clean = mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    vox = voxel_inertia(mesh, mass, cap)
    if vox is None:
        if clean:
            return (*analytic_inertia(mesh, mass), "解析", diag)
        rep = repair_watertight(mesh)
        if rep.is_watertight and rep.is_winding_consistent and rep.volume > 0:
            return (*analytic_inertia(rep, mass), "补洞解析", diag)
        return (*analytic_inertia(mesh.convex_hull, mass), "凸包*", diag)
    vcom, vinertia, conv, vvol = vox
    diag["conv"] = conv
    if clean and abs(mesh.volume - vvol) / vvol < VOX_VOL_TOL:
        acom, ainertia = analytic_inertia(mesh, mass)
        diag["cross_com"] = float(np.linalg.norm(vcom - acom)) / bbox_diag(mesh)
        diag["cross_i"] = principal_reldiff(vinertia, ainertia)
        return acom, ainertia, "解析", diag
    rep = repair_watertight(mesh)
    if rep.is_watertight and rep.is_winding_consistent and rep.volume > 0:
        rcom, rinertia = analytic_inertia(rep, mass)
        diag["cross_com"] = float(np.linalg.norm(vcom - rcom)) / bbox_diag(mesh)
        diag["cross_i"] = principal_reldiff(vinertia, rinertia)
        if (
            abs(rep.volume - vvol) / vvol < VOX_VOL_TOL
            and diag["cross_com"] < CROSS_COM_TOL
            and diag["cross_i"] < CROSS_I_TOL
        ):
            return rcom, rinertia, "补洞解析", diag
    return vcom, vinertia, "WN-体素", diag


def validate_inertia(name, inertia):
    eig = np.linalg.eigvalsh(inertia)
    if eig[0] <= 0:
        raise ValueError(f"{name}: 惯量张量非正定 eig={eig}")
    if eig[0] + eig[1] < eig[2] * (1 - 1e-6):
        raise ValueError(f"{name}: 主惯量不满足三角不等式 eig={eig}")


def link_inertia(task):
    name, link, frame, mesh_dir, cap = task
    pieces = []
    filenames = link["mesh_files"]
    offsets = link.get("mesh_origins", [[0, 0, 0]] * len(filenames))
    for filename, offset in zip(filenames, offsets, strict=True):
        piece = trimesh.load_mesh(mesh_dir / filename)
        piece.apply_translation(offset)
        pieces.append(piece)
    mesh = cast(trimesh.Trimesh, trimesh.util.concatenate(pieces))
    mass = link["mass"]
    com, inertia, track, diag = compute_inertia_from_mesh(mesh, mass, cap)
    validate_inertia(name, inertia)
    return {
        "name": name,
        "mass": mass,
        "com": frame.T @ com,
        "inertia_full": frame.T @ inertia @ frame,
        "com_delta_mm": float(np.linalg.norm(com - link["com_link"]) * 1000),
        "principal_delta": principal_reldiff(inertia, link["inertia_com"]),
        "track": track,
        "faces": len(mesh.faces),
        "volume": float(abs(mesh.volume)),
        **diag,
    }


def twin_name(name):
    if name.startswith("waist_left_"):
        return "waist_right_" + name[len("waist_left_") :]
    if name.startswith("waist_right_"):
        return "waist_left_" + name[len("waist_right_") :]
    if name.startswith("left_"):
        return "right_" + name[len("left_") :]
    if name.startswith("right_"):
        return "left_" + name[len("right_") :]
    return None


def grade_one(d, results):
    if d["track"] == "凸包*":
        return "LOW", "凸包兜底,几何高估,需人工核对"
    note = ""
    twin = d.get("twin")
    if twin:
        o = results[twin]
        vbad = d["twin_vol"] is not None and d["twin_vol"] > TWIN_VOL_TOL
        ibad = d["twin_i"] is not None and d["twin_i"] > TWIN_I_TOL
        fbad = d["faces"] * TWIN_FACE_RATIO <= o["faces"]
        if vbad or ibad or fbad:
            worse = fbad or (
                d["track"] != "解析"
                and o["track"] == "解析"
                and d["faces"] <= o["faces"]
            )
            if worse:
                return "LOW", (
                    f"与镜像件{twin}不一致(面数{d['faces']}vs{o['faces']},"
                    f"体积差{(d['twin_vol'] or 0) * 100:.0f}%,I差{(d['twin_i'] or 0) * 100:.0f}%),"
                    "疑似抽面/几何缺失,需CAD重导"
                )
            note = "(注:镜像件几何疑似缺失)"
    if d["track"] == "解析":
        return "HIGH", "水密网格解析(精确)" + note
    conv_ok = (
        d["conv"] is not None and np.isfinite(d["conv"]) and d["conv"] < VOX_CONV_TOL
    )
    cross_ok = (
        d["cross_com"] is not None
        and d["cross_com"] < CROSS_COM_TOL
        and d["cross_i"] is not None
        and d["cross_i"] < CROSS_I_TOL
    )
    if d["track"] == "补洞解析" and cross_ok:
        return "HIGH", "补洞解析,体素独立互校一致" + note
    if conv_ok and cross_ok:
        return "HIGH", "体素收敛+补洞解析互校一致" + note
    if conv_ok or cross_ok:
        return "MEDIUM", "体素收敛/互校其一,无双重确认" + note
    return "MEDIUM", "体素未充分收敛且无独立互校" + note


def grade_confidence(results):
    for name, d in results.items():
        t = twin_name(name)
        d["twin"] = t if t in results else None
    for name, d in results.items():
        tv = ti = fr = None
        t = d["twin"]
        if t:
            o = results[t]
            tv = abs(d["volume"] - o["volume"]) / max(o["volume"], 1e-12)
            ti = principal_reldiff(
                d["inertia_full"], o["inertia_full"], d["mass"], o["mass"]
            )
            fr = max(d["faces"], o["faces"]) / max(min(d["faces"], o["faces"]), 1)
        d["twin_vol"], d["twin_i"], d["face_ratio"] = tv, ti, fr
    for name, d in results.items():
        d["grade"], d["reason"] = grade_one(d, results)


def format_row(d):
    eig = np.linalg.eigvalsh(d["inertia_full"])
    extra = []
    if d["conv"] is not None and np.isfinite(d["conv"]):
        extra.append(f"收敛{d['conv'] * 100:.1f}%")
    if d["cross_com"] is not None:
        extra.append(
            f"互校{d['cross_com'] * 100:.1f}%/{(d['cross_i'] or 0) * 100:.1f}%"
        )
    if d.get("twin_vol") is not None:
        extra.append(f"镜像{d['twin_vol'] * 100:.0f}%/{d['face_ratio']:.1f}x")
    tail = ("  " + " ".join(extra)) if extra else ""
    return (
        f"[{d['grade']:<6}] {d['name']:36s} m={d['mass']:.4g}kg "
        f"com=[{d['com'][0]:.4f} {d['com'][1]:.4f} {d['com'][2]:.4f}] "
        f"I=[{eig[0]:.4g} {eig[1]:.4g} {eig[2]:.4g}] ({d['track']}) "
        f"与 CAD 差异 {d['com_delta_mm']:.2f} mm / {d['principal_delta']:.1%}{tail}"
    )


def analyze(root, workers=None):
    links = json.loads((root / "tools/links.json").read_text())["links"]
    frames = json.loads((root / "tools/design_ledger.json").read_text())["link_frames"]
    workers = plan_workers(len(links)) if workers is None else workers
    cap = 2_000_000 if workers == 1 else max_cells(workers)
    tasks = [
        (
            name,
            link,
            Rotation.from_euler(
                "xyz", frames[name]["rotation_from_cad_frame_rpy"]
            ).as_matrix(),
            root / "meshes",
            cap,
        )
        for name, link in links.items()
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            computed = list(pool.map(link_inertia, tasks))
    else:
        computed = [link_inertia(task) for task in tasks]
    results = {row["name"]: row for row in computed}
    grade_confidence(results)
    print(f"{root.name} STL 均匀密度估算，按连杆坐标系输出。")
    for row in results.values():
        print(format_row(row))
        if row["grade"] != "HIGH":
            print(f"    {row['reason']}")
    return results


if __name__ == "__main__":
    analyze(ROOT)
