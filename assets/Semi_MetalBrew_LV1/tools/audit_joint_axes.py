import json

import numpy as np
from model_data import AXES, HERE, M_ROB, ORIGINS_CAD, body_tree


def main():
    facts = json.loads((HERE / "geometry_facts.json").read_text())
    links = json.loads((HERE / "links.json").read_text())["links"]
    results = {}
    for link, (parent, _) in body_tree().items():
        if link in AXES:
            paths = links[link]["source_paths"] + links[parent]["source_paths"]
            circles = [
                circle
                for fact in facts
                if fact["owner"] in paths
                for circle in fact["circles"]
            ]
            axis = M_ROB.T @ AXES[link]
            candidates = [
                (
                    float(
                        np.linalg.norm(
                            np.cross(
                                ORIGINS_CAD[link] - circle[1:4],
                                np.array(circle[4:7]) / np.linalg.norm(circle[4:7]),
                            )
                        )
                    ),
                    circle,
                )
                for circle in circles
                if abs(np.dot(axis, circle[4:7])) > 0.999 and circle[0] > 1
            ]
            distance, circle = min(candidates, key=lambda item: item[0])
            results[link] = {"axis_gap_mm": distance, "circle_cad_mm": circle}
            assert distance < 0.01
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
