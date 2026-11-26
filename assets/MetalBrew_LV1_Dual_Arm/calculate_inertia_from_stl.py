from tools.mesh_tools import ROOT, reference_tool

if __name__ == "__main__":
    reference_tool("calculate_inertia_from_stl").analyze(ROOT, workers=1)
