import argparse
import sys
from pathlib import Path

import numpy as np
import openvdb


SCRIPT_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_FOLDER))

from uni_reader import read_uni_file


def convert_file(input_file, output_file):
    _, density = read_uni_file(input_file)

    density = np.array(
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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    separator_index = sys.argv.index("--")
    script_arguments = sys.argv[separator_index + 1:]
    args = parser.parse_args(script_arguments)

    input_folder = Path(args.input).resolve()
    output_folder = Path(args.output).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    uni_files = sorted(input_folder.glob("density_*.uni"))

    print("Frames:", len(uni_files))

    for index, input_file in enumerate(uni_files):
        output_file = output_folder / (
            input_file.stem + ".vdb"
        )

        convert_file(input_file, output_file)

        print(
            f"Converted {index + 1}/{len(uni_files)}: "
            f"{output_file.name}"
        )

    print("VDB conversion complete.")


if __name__ == "__main__":
    main()