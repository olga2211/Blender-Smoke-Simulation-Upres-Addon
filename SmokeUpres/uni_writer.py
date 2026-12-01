from pathlib import Path
import gzip
import struct

import numpy as np


HEADER_SIZE = 292
INFO_SIZE = 252


def write_uni_file(file_path, grid, template_header):
    """
    Write a scalar 3D NumPy grid as a compressed Mantaflow MNT3 file.

    grid shape must be (z, y, x).
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    grid = np.asarray(grid, dtype="<f4")

    if grid.ndim != 3:
        raise ValueError("The grid must be a 3D array.")

    dim_z, dim_y, dim_x = grid.shape

    header = bytearray(HEADER_SIZE)

    header[0:4] = b"MNT3"

    struct.pack_into(
        "<6i",
        header,
        4,
        dim_x,
        dim_y,
        dim_z,
        template_header.get("grid_type", 1),
        template_header.get("element_type", 1),
        4,
    )

    info = template_header.get("info", "SmokeUpres generated volume")
    info_bytes = info.encode("utf-8")[:INFO_SIZE - 1]

    header[28:28 + len(info_bytes)] = info_bytes

    struct.pack_into(
        "<i",
        header,
        280,
        template_header.get("dim_t", 0),
    )

    struct.pack_into(
        "<Q",
        header,
        284,
        template_header.get("timestamp", 0),
    )

    with gzip.open(file_path, "wb") as file:
        file.write(header)
        file.write(grid.tobytes(order="C"))

    print("Wrote:", file_path)
    print("Shape:", grid.shape)