import argparse
from pathlib import Path

import numpy as np
import openvdb

import sys
from pathlib import Path

SCRIPT_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_FOLDER))

from uni_reader import read_uni_file



def write_vdb_file(input_file, output_file):
    _, density = read_uni_file(input_file)

    density = np.asarray(
        density,
        dtype=np.float32,
        order="C",
        copy=True,
    )

    grid = openvdb.FloatGrid()
    grid.copyFromArray(
        density,
        (0, 0, 0),
        0.0,
    )
    grid.name = "density"

    try:
        grid.gridClass = openvdb.GridClass.FOG_VOLUME
    except AttributeError:
        pass

    openvdb.write(
        str(output_file),
        grids=[grid],
    )

    print("Input:", input_file)
    print("Output:", output_file)
    print("Shape:", density.shape)
    print("Minimum:", density.min())
    print("Maximum:", density.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    try:
        separator_index = sys.argv.index("--")
        script_arguments = sys.argv[separator_index + 1:]
    except ValueError:
        script_arguments = []

    args = parser.parse_args(script_arguments)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    write_vdb_file(
        Path(args.input),
        output_path,
    )