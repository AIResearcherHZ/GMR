import json

from model_data import NODES, STEP
from step_export_links import read_shapes


def main():
    shapes = read_shapes(STEP)
    expected = {path for path, node in NODES.items() if node["own"]}
    found = {owner for _, owner, _ in shapes}
    print(
        json.dumps(
            {
                "missing_material_nodes": sorted(expected - found),
                "geometry_without_material_node": [
                    path for path, owner, _ in shapes if owner is None
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
