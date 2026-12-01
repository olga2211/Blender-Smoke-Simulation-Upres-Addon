from pathlib import Path
import gzip
import struct

import numpy as np


HEADER_SIZE = 292
INFO_SIZE = 252


def read_uni_file(file_path):
    """
    Read one Mantaflow MNT3 .uni scalar-grid file.

    Returns:
        header: dictionary containing file metadata
        grid: NumPy array with shape (z, y, x)
    """

    file_path = Path(file_path)

    with gzip.open(file_path, "rb") as file:
        header_bytes = file.read(HEADER_SIZE)

        if len(header_bytes) != HEADER_SIZE:
            raise ValueError("The file header is incomplete.")

        magic = header_bytes[0:4]
        if magic != b"MNT3":
            raise ValueError(f"Unsupported .uni format: {magic!r}")

        # Header layout:
        # 4-byte magic
        # 6 little-endian integers
        # 252-byte information string
        # 1 integer
        # 1 unsigned long long
        dimensions = struct.unpack_from("<6i", header_bytes, offset=4)

        dim_x, dim_y, dim_z, grid_type, element_type, bytes_per_element = dimensions

        info_start = 28
        info_end = info_start + INFO_SIZE
        info = header_bytes[info_start:info_end].split(b"\0", 1)[0].decode(
            "utf-8", errors="replace"
        )

        dim_t = struct.unpack_from("<i", header_bytes, offset=280)[0]
        timestamp = struct.unpack_from("<Q", header_bytes, offset=284)[0]

        if bytes_per_element != 4:
            raise ValueError(
                f"Expected 4-byte values, but found {bytes_per_element} bytes."
            )

        number_of_values = dim_x * dim_y * dim_z
        data = file.read()

    expected_bytes = number_of_values * bytes_per_element

    if len(data) != expected_bytes:
        raise ValueError(
            f"Unexpected data size: expected {expected_bytes} bytes, "
            f"but found {len(data)} bytes."
        )

    grid = np.frombuffer(data, dtype="<f4").reshape((dim_z, dim_y, dim_x))

    header = {
        "magic": magic.decode("ascii"),
        "dim_x": dim_x,
        "dim_y": dim_y,
        "dim_z": dim_z,
        "grid_type": grid_type,
        "element_type": element_type,
        "bytes_per_element": bytes_per_element,
        "info": info,
        "dim_t": dim_t,
        "timestamp": timestamp,
    }

    return header, grid


def read_uni_files(folder_path):
    """
    Read all density .uni files in a folder.

    Returns:
        headers: list of metadata dictionaries
        frames: list of NumPy arrays
    """

    folder_path = Path(folder_path)

    file_paths = sorted(folder_path.glob("density_*.uni"))

    if not file_paths:
        raise FileNotFoundError(
            f"No density .uni files found in {folder_path}"
        )

    headers = []
    frames = []

    for file_path in file_paths:
        header, grid = read_uni_file(file_path)
        headers.append(header)
        frames.append(grid)

    return headers, frames


def iter_density_pairs(dataset_folder):
    """
    Yield one matching low/high density pair at a time.

    This avoids loading the entire 15 GB dataset into memory.
    """

    dataset_folder = Path(dataset_folder)

    simulation_folders = sorted(
        dataset_folder.glob("simulation_*")
    )

    for simulation_folder in simulation_folders:
        low_files = sorted(
            simulation_folder.glob("density_low_*.uni")
        )

        for low_file in low_files:
            frame_number = low_file.stem.split("_")[-1]

            high_file = simulation_folder / (
                f"density_high_{frame_number}.uni"
            )

            if not high_file.exists():
                raise FileNotFoundError(
                    f"Missing matching high-resolution file: {high_file}"
                )

            low_header, low_grid = read_uni_file(low_file)
            high_header, high_grid = read_uni_file(high_file)

            yield {
                "simulation": simulation_folder.name,
                "frame": int(frame_number),
                "low_header": low_header,
                "low_grid": low_grid,
                "high_header": high_header,
                "high_grid": high_grid,
            }


if __name__ == "__main__":
    data_folder = Path("cache/data")
    first_file = data_folder / "density_0001.uni"

    header, grid = read_uni_file(first_file)

    print("Header:")
    print(header)

    print("\nGrid information:")
    print("Shape:", grid.shape)
    print("Data type:", grid.dtype)
    print("Minimum:", grid.min())
    print("Maximum:", grid.max())
    print("Mean:", grid.mean())

    headers, frames = read_uni_files(data_folder)

    print("\nAll frames:")
    print("Number of frames:", len(frames))
    print("First frame shape:", frames[0].shape)


