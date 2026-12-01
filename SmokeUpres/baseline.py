from pathlib import Path

import numpy as np

from uni_reader import read_uni_file


def nearest_neighbor_upscale(grid, scale_factor):
    """
    Enlarge a 3D grid by repeating each voxel.
    """

    enlarged = np.repeat(grid, scale_factor, axis=0)
    enlarged = np.repeat(enlarged, scale_factor, axis=1)
    enlarged = np.repeat(enlarged, scale_factor, axis=2)

    return enlarged


if __name__ == "__main__":
    project_folder = Path(__file__).resolve().parent.parent

    input_file = project_folder / "cache" / "data" / "density_0001.uni"
    output_file = project_folder / "cache" / "data" / "density_upscaled_0001.npy"

    _, density = read_uni_file(input_file)

    scale_factor = 4
    upscaled_density = nearest_neighbor_upscale(density, scale_factor)

    np.save(output_file, upscaled_density)

    print("Original shape:", density.shape)
    print("Upscaled shape:", upscaled_density.shape)
    print("Saved to:", output_file)
    print("Minimum:", upscaled_density.min())
    print("Maximum:", upscaled_density.max())