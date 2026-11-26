from model_data import NODES, STEP, classify
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from step_export_links import read_shapes


def main():
    for path, owner, shape in read_shapes(STEP):
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        source = owner or path
        mass = NODES[owner]["own"]["mass_kg"] if owner else None
        print(
            f"{classify(source):42s} volume={props.Mass() / 1000:.6f} cm3 source_mass={mass} kg {path}"
        )


if __name__ == "__main__":
    main()
