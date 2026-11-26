import importlib.util
from pathlib import Path

from trimesh.exchange.stl import export_stl

ROOT = Path(__file__).resolve().parent.parent
MAX_STL_BYTES = 2_000_000
TARGET_FACES = 38_000


def reference_tool(name):
    path = ROOT.parent / "Semi_MetalBrew_LV1" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stl_bytes(mesh):
    data = export_stl(mesh)
    if len(data) >= MAX_STL_BYTES:
        raise ValueError(f"减面后 STL 仍超过大小限制: {len(data)} 字节")
    return data
