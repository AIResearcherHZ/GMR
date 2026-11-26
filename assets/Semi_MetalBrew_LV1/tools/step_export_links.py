import argparse
import hashlib
import math
import struct
from pathlib import Path

import fast_simplification
import gpytoolbox
import mapbox_earcut
import numpy as np
from model_data import (
    HERE,
    MAX_STL_BYTES,
    MODEL,
    NODES,
    ORIGINS_CAD,
    ROOT,
    STEP,
    classify,
    configuration,
    dump,
    model_links,
    source_links,
    to_robot,
)
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepClass3d import BRepClass3d
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.collections import Sequence_TDF_Label
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_SOLID,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from shapely.geometry import Polygon

MAX_MESH_FACES = (MAX_STL_BYTES - 85) // 50
SURFACE_ERROR_LIMIT_M = 0.001


def get_name(label):
    value = TDataStd_Name()
    return (
        value.Get().ToExtString()
        if label.FindAttribute(TDataStd_Name.GetID_s(), value)
        else "?"
    )


def normalize_path(path):
    parts = path.split("/")
    roots = {key.split("/")[1] for key in NODES if key != "/"}
    start = next(index for index, part in enumerate(parts) if part in roots)
    return "/" + "/".join(parts[start:])


def read_shapes(step):
    document = TDocStd_Document(TCollection_ExtendedString(MODEL))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP 读取失败: {step}")
    reader.Transfer(document)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    leaves = []

    def walk(label, location, parent_path, inherited):
        accumulated = location.Multiplied(tool.GetLocation_s(label))
        target = label
        if tool.IsReference_s(label):
            target = TDF_Label()
            tool.GetReferredShape_s(label, target)
        name = get_name(label)
        path = parent_path + "/" + (get_name(target) if name == "?" else name)
        source_path = next(
            (
                candidate
                for candidate in NODES
                if candidate != "/" and path.endswith(candidate)
            ),
            None,
        )
        owner = source_path if source_path and NODES[source_path]["own"] else inherited
        if tool.IsAssembly_s(target):
            children = Sequence_TDF_Label()
            tool.GetComponents_s(target, children)
            for index in range(1, children.Length() + 1):
                walk(children.Value(index), accumulated, path, owner)
            return
        shape = tool.GetShape_s(target)
        shape = shape.Located(accumulated.Multiplied(shape.Location()))
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        if not box.IsVoid():
            leaves.append((normalize_path(path), owner, shape))

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for index in range(1, roots.Length() + 1):
        walk(roots.Value(index), TopLoc_Location(), "", None)
    return leaves


def planar_face_mesh(face, origin_robot):
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() != GeomAbs_Plane:
        raise ValueError("无法三角化非平面曲面")
    plane = surface.Plane()
    center = plane.Location()
    center = np.array([center.X(), center.Y(), center.Z()])
    directions = [plane.XAxis().Direction(), plane.YAxis().Direction()]
    axes = np.array([[v.X(), v.Y(), v.Z()] for v in directions])
    outer = BRepTools.OuterWire_s(face)
    wires = []
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        wires.append(TopoDS.Wire(explorer.Current()))
        explorer.Next()
    wires.sort(key=lambda wire: not wire.IsSame(outer))
    vertices, ends = [], []
    for wire in wires:
        explorer = BRepTools_WireExplorer(wire, face)
        while explorer.More():
            edge = explorer.Current()
            curve = BRepAdaptor_Curve(edge)
            sampler = GCPnts_QuasiUniformDeflection(curve, 0.005)
            points = [sampler.Value(i) for i in range(1, sampler.NbPoints() + 1)]
            if edge.Orientation() == TopAbs_REVERSED:
                points.reverse()
            vertices.extend(
                [[point.X(), point.Y(), point.Z()] for point in points[:-1]]
            )
            explorer.Next()
        ends.append(len(vertices))
    vertices = np.asarray(vertices)
    planar = np.ascontiguousarray((vertices - center) @ axes.T)
    rings = np.split(planar, ends[:-1])
    polygon = Polygon(rings[0], rings[1:]).buffer(0)
    polygons = [polygon] if polygon.geom_type == "Polygon" else list(polygon.geoms)
    pieces = []
    for polygon in polygons:
        rings = [np.asarray(polygon.exterior.coords)[:-1]] + [
            np.asarray(ring.coords)[:-1] for ring in polygon.interiors
        ]
        points = np.concatenate(rings)
        ends = np.cumsum([len(ring) for ring in rings], dtype=np.uint32)
        indices = mapbox_earcut.triangulate_float64(points, ends).reshape(-1, 3)
        pieces.append(points[indices])
    uv_triangles = np.concatenate(pieces)
    planar = uv_triangles.reshape(-1, 2)
    vertices = planar @ axes + center
    indices = np.arange(len(vertices)).reshape(-1, 3)
    a, b, c = planar[indices].transpose(1, 0, 2)
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, properties)
    if abs(np.abs(signed).sum() / 2 - properties.Mass()) > max(
        0.1, properties.Mass() * 0.002
    ):
        BRepTools.Write_s(face, "/tmp/s7_bad_planar_face.brep")
        raise ValueError(
            f"平面约束三角化面积不一致: {np.abs(signed).sum() / 2}, {properties.Mass()}, rings={ends}"
        )
    reverse = signed < 0 if face.Orientation() != TopAbs_REVERSED else signed > 0
    indices[reverse] = indices[reverse][:, [0, 2, 1]]
    points = np.array([to_robot(point) for point in vertices]) - origin_robot
    return points[indices]


def shape_mesh_robot(shape, origin_robot):
    shells = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        shells.append(BRepClass3d.OuterShell_s(TopoDS.Solid(explorer.Current())))
        explorer.Next()
    triangles = []
    for shell in shells or [shape]:
        merged = ShapeUpgrade_UnifySameDomain(shell, True, True, False)
        merged.SetLinearTolerance(1e-5)
        merged.SetAngularTolerance(1e-6)
        merged.Build()
        triangles.append(surface_mesh_robot(merged.Shape(), origin_robot))
    return np.concatenate(triangles)


def surface_mesh_robot(shape, origin_robot):
    linear, angular = 0.1, 0.3
    BRepMesh_IncrementalMesh(shape, linear, False, angular, False)
    triangles = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if (
            triangulation is None
            and BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane
        ):
            triangles.append(planar_face_mesh(face, origin_robot))
            explorer.Next()
            continue
        if triangulation is None:
            properties = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, properties)
            area = properties.Mass()
            u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
            if u1 - u0 >= 2 * math.pi - 0.01:
                u0, u1 = 0, 2 * math.pi
            rebuilt = BRepBuilderAPI_MakeFace(
                BRep_Tool.Surface_s(face), u0, u1, v0, v1, 1e-7
            ).Face()
            rebuilt.Orientation(face.Orientation())
            BRepGProp.SurfaceProperties_s(rebuilt, properties)
            if abs(properties.Mass() - area) > max(1e-7, area * 1e-8):
                BRepTools.Write_s(face, "/tmp/s7_bad_curved_face.brep")
                raise ValueError(
                    f"曲面重建面积不一致: {area}, {properties.Mass()}, {u0, u1, v0, v1}"
                )
            BRepMesh_IncrementalMesh(rebuilt, linear, False, angular, False)
            triangulation = BRep_Tool.Triangulation_s(rebuilt, location)
            if triangulation is None:
                raise ValueError("重建曲面三角化失败")
        transform = location.Transformation()
        vertices = np.empty((triangulation.NbNodes(), 3))
        for index in range(1, triangulation.NbNodes() + 1):
            point = triangulation.Node(index).Transformed(transform)
            vertices[index - 1] = (
                to_robot([point.X(), point.Y(), point.Z()]) - origin_robot
            )
        indices = (
            np.array(
                [
                    triangulation.Triangle(index).Get()
                    for index in range(1, triangulation.NbTriangles() + 1)
                ]
            )
            - 1
        )
        if face.Orientation() == TopAbs_REVERSED:
            indices = indices[:, [0, 2, 1]]
        triangles.append(vertices[indices])
        explorer.Next()
    return np.concatenate(triangles)


def write_stl(path, triangles):
    records = np.zeros(
        len(triangles),
        dtype=np.dtype(
            [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
        ),
    )
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, lengths[:, None], out=normals, where=lengths[:, None] > 0)
    records.getfield(np.dtype(("<f4", (3,))), 0)[:] = normals
    records.getfield(np.dtype(("<f4", (3, 3))), 12)[:] = triangles
    with path.open("wb") as output:
        output.write(bytes(80))
        output.write(struct.pack("<I", len(records)))
        output.write(records.tobytes())


def geometry_facts(shapes):
    facts = []
    for path, owner, shape in shapes:
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, properties)
        center = properties.CentreOfMass()
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        circles = set()
        explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while explorer.More():
            curve = BRepAdaptor_Curve(TopoDS.Edge(explorer.Current()))
            if curve.GetType() == GeomAbs_Circle:
                circle = curve.Circle()
                point, direction = circle.Location(), circle.Axis().Direction()
                if circle.Radius() > 1:
                    circles.add(
                        tuple(
                            round(value, 8)
                            for value in (
                                circle.Radius(),
                                point.X(),
                                point.Y(),
                                point.Z(),
                                direction.X(),
                                direction.Y(),
                                direction.Z(),
                            )
                        )
                    )
            explorer.Next()
        material = NODES[owner]["own"]
        facts.append(
            {
                "path": path,
                "owner": owner,
                "link": classify(owner),
                "volume_mm3": properties.Mass(),
                "com_mm": [center.X(), center.Y(), center.Z()],
                "bbox_cad_mm": np.array(
                    [box.CornerMin().Coord(), box.CornerMax().Coord()]
                ).tolist(),
                "mass_kg": material["mass_kg"],
                "density_kg_m3": material["mass_kg"] / (properties.Mass() * 1e-9),
                "circles": sorted(circles),
            }
        )
    return facts


def mesh_samples(vertices, faces):
    return np.concatenate((vertices[np.unique(faces)], vertices[faces].mean(axis=1)))


def nondegenerate(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-16]


def indexed_mesh(triangles):
    vertices, inverse = np.unique(
        triangles.reshape(-1, 3).astype(np.float32), axis=0, return_inverse=True
    )
    vertices = vertices.astype(np.float64)
    return vertices, nondegenerate(vertices, inverse.reshape(-1, 3))


def surface_error(vertices, faces, samples, reduced_vertices, reduced_faces):
    before = gpytoolbox.squared_distance(
        samples, reduced_vertices, reduced_faces, use_cpp=True
    )[0]
    after = gpytoolbox.squared_distance(
        mesh_samples(reduced_vertices, reduced_faces), vertices, faces, use_cpp=True
    )[0]
    return float(np.sqrt(max(before.max(), after.max())))


def reduce_part(triangles):
    if len(triangles) < 500:
        return triangles, 0.0
    vertices, faces = indexed_mesh(triangles)
    samples = mesh_samples(vertices, faces)
    for cell_size in (0.001, 0.000875, 0.00075, 0.000625, 0.0005, 0.000375):
        _, groups = np.unique(
            np.floor(vertices / cell_size).astype(np.int32), axis=0, return_inverse=True
        )
        counts = np.bincount(groups)
        reduced_vertices = (
            np.column_stack(
                [np.bincount(groups, weights=axis) / counts for axis in vertices.T]
            )
            .astype(np.float32)
            .astype(np.float64)
        )
        reduced_faces = nondegenerate(reduced_vertices, groups[faces])
        _, indices = np.unique(
            np.sort(reduced_faces, axis=1), axis=0, return_index=True
        )
        reduced_faces = reduced_faces[np.sort(indices)]
        if not 0 < len(reduced_faces) < len(triangles):
            continue
        reduced = reduced_vertices[reduced_faces]
        error = surface_error(vertices, faces, samples, reduced_vertices, reduced_faces)
        if error <= SURFACE_ERROR_LIMIT_M:
            return reduced, error
    return triangles, 0.0


def compact_parts(parts, reduced, errors):
    counts = np.array([len(part) for part in reduced])
    if counts.sum() <= MAX_MESH_FACES:
        return reduced, errors
    minimum = np.minimum(counts, 160)
    remaining = counts - minimum
    budgets = minimum + remaining * (MAX_MESH_FACES - minimum.sum()) // remaining.sum()
    meshes, measured = [], []
    for original, part, error, budget in zip(
        parts, reduced, errors, budgets, strict=True
    ):
        if len(part) <= budget:
            meshes.append(part)
            measured.append(error)
            continue
        vertices, faces = indexed_mesh(original)
        samples = mesh_samples(vertices, faces)
        compact_vertices, compact_faces = indexed_mesh(part)
        candidates = []
        for aggression in (2, 3, 4, 5, 7, 10):
            v, f = fast_simplification.simplify(
                compact_vertices,
                compact_faces,
                target_count=int(budget),
                agg=aggression,
            )
            v = v.astype(np.float32).astype(np.float64)
            f = nondegenerate(v, f)
            if 0 < len(f) <= budget:
                distance = surface_error(vertices, faces, samples, v, f)
                candidates.append((distance, v[f]))
                if distance <= SURFACE_ERROR_LIMIT_M:
                    break
        if not candidates:
            raise ValueError(f"零件无法从 {len(part)} 面压缩至 {budget} 面")
        distance, mesh = min(candidates, key=lambda candidate: candidate[0])
        meshes.append(mesh)
        measured.append(distance)
    return meshes, measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--links", nargs="+", choices=sorted(ORIGINS_CAD))
    parser.add_argument("--step", type=Path, default=STEP)
    args = parser.parse_args()
    all_shapes = read_shapes(args.step)
    facts = geometry_facts(all_shapes)
    geometry = {part["owner"]: part for part in facts}
    payload = source_links(geometry, configuration(geometry)[0])
    payload["links"] = model_links(payload)
    expected = {key for key, node in NODES.items() if node["own"]}
    represented = {owner for _, owner, _ in all_shapes}
    assert expected == represented
    by_path = {owner: shape for _, owner, shape in all_shapes}
    mesh_dir = ROOT / "meshes"
    mesh_dir.mkdir(exist_ok=True)
    selected = set(args.links or payload["links"])
    for link in sorted(selected):
        data = payload["links"][link]
        origin = np.array(data["origin"])
        parts = [
            shape_mesh_robot(by_path[path], origin) for path in data["source_paths"]
        ]
        reduced, errors = zip(*(reduce_part(part) for part in parts), strict=True)
        reduced, errors = compact_parts(parts, reduced, errors)
        triangles = np.concatenate(reduced)
        if len(triangles) > MAX_MESH_FACES:
            raise ValueError(f"{link}: {len(triangles)} 面超出 STL 大小限制")
        filename = f"{link}.STL"
        write_stl(mesh_dir / filename, triangles)
        mesh_bounds = np.stack([triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))])
        data["mesh_reduction"] = {
            "source_triangles": sum(map(len, parts)),
            "sampled_surface_error_m": max(errors),
        }
        box = Bnd_Box()
        for path in data["source_paths"]:
            BRepBndLib.AddOptimal_s(by_path[path], box, False, False)
        values = np.array([box.CornerMin().Coord(), box.CornerMax().Coord()])
        corners = np.array(np.meshgrid(*zip(values[0], values[1]))).T.reshape(-1, 3)
        corners = np.array([to_robot(point) for point in corners]) - origin
        step_bounds = np.stack([corners.min(axis=0), corners.max(axis=0)])
        data.update(
            mesh_files=[filename],
            mesh_origins=[[0, 0, 0]],
            bbox_mesh_local_m=mesh_bounds.tolist(),
            bbox_step_local_m=step_bounds.tolist(),
            bbox_max_error_m=float(np.max(np.abs(mesh_bounds - step_bounds))),
            triangles=len(triangles),
        )
        print(
            f"{link}: {len(triangles)} triangles, {data['mass']:.9f} kg",
            flush=True,
        )
    if args.links:
        import json

        previous = json.loads((HERE / "links.json").read_text(encoding="utf-8"))
        for link in selected:
            previous["links"][link] = payload["links"][link]
        payload = previous
    filenames = {
        name for link in payload["links"].values() for name in link["mesh_files"]
    }
    for path in mesh_dir.glob("*.STL"):
        if path.name not in filenames:
            path.unlink()
    with args.step.open("rb") as step_file:
        step_sha256 = hashlib.file_digest(step_file, "sha256").hexdigest()
    payload["metadata"].pop("surface_error_limit_m", None)
    payload["metadata"].update(
        step=args.step.name,
        step_sha256=step_sha256,
        mesh_status="exported_from_step",
        geometry_only_paths=[path for path, owner, _ in all_shapes if owner is None],
        represented_material_nodes=len(expected),
        physical_meshes=True,
        mesh_policy="per_physical_link",
        closed_internal_shells_removed=True,
        cad_faces_merged="same_domain_before_tessellation",
        mesh_max_stl_bytes=MAX_STL_BYTES,
        initial_surface_error_limit_m=SURFACE_ERROR_LIMIT_M,
        linear_deflection_mm=0.1,
        angular_deflection_rad=0.3,
    )
    dump(HERE / "geometry_facts.json", facts)
    dump(HERE / "links.json", payload)


if __name__ == "__main__":
    main()
