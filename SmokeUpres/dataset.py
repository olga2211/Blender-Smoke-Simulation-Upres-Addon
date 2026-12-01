from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


from uni_reader import read_uni_file


class SmokePatchDataset(Dataset):
    def __init__(
        self,
        dataset_folder,
        low_patch_size=16,
        scale_factor=4,
        patches_per_frame=4,
        simulation_ids=None,
    ):
        self.dataset_folder = Path(dataset_folder)
        self.low_patch_size = low_patch_size
        self.scale_factor = scale_factor
        self.high_patch_size = low_patch_size * scale_factor
        self.patches_per_frame = patches_per_frame

        self.pairs = []

        if simulation_ids is None:
            simulation_folders = sorted(
                self.dataset_folder.glob("simulation_*")
            )
        else:
            simulation_folders = [
                self.dataset_folder / f"simulation_{i:04d}"
                for i in simulation_ids
                if (self.dataset_folder / f"simulation_{i:04d}").exists()
            ]

        for simulation_folder in simulation_folders:
            for low_file in sorted(
                simulation_folder.glob("density_low_*.uni")
            ):
                frame_number = low_file.stem.split("_")[-1]

                high_file = simulation_folder / (
                    f"density_high_{frame_number}.uni"
                )

                if high_file.exists():
                    self.pairs.append((low_file, high_file))

        if not self.pairs:
            raise RuntimeError("No matching low/high density pairs found.")

    def __len__(self):
        return len(self.pairs) * self.patches_per_frame

    def __getitem__(self, index):
        pair_index = index // self.patches_per_frame

        low_file, high_file = self.pairs[pair_index]

        _, low_grid = read_uni_file(low_file)
        _, high_grid = read_uni_file(high_file)

        low_size = self.low_patch_size
        high_size = self.high_patch_size

        max_z = low_grid.shape[0] - low_size
        max_y = low_grid.shape[1] - low_size
        max_x = low_grid.shape[2] - low_size

        rng = np.random.default_rng(index)
        
        active_voxels = np.argwhere(low_grid > 1e-6)

        if len(active_voxels) > 0:
            active_voxel = active_voxels[
                rng.integers(0, len(active_voxels))
            ]

            z = int(np.clip(
                active_voxel[0] - low_size // 2,
                0,
                max_z,
            ))

            y = int(np.clip(
                active_voxel[1] - low_size // 2,
                0,
                max_y,
            ))

            x = int(np.clip(
                active_voxel[2] - low_size // 2,
                0,
                max_x,
            ))
        else:
            z = rng.integers(0, max_z + 1)
            y = rng.integers(0, max_y + 1)
            x = rng.integers(0, max_x + 1)

        low_patch = low_grid[
            z:z + low_size,
            y:y + low_size,
            x:x + low_size,
        ]

        high_z = z * self.scale_factor
        high_y = y * self.scale_factor
        high_x = x * self.scale_factor

        high_patch = high_grid[
            high_z:high_z + high_size,
            high_y:high_y + high_size,
            high_x:high_x + high_size,
        ]

        low_tensor = torch.from_numpy(
            np.ascontiguousarray(low_patch)
        ).float().unsqueeze(0)

        high_tensor = torch.from_numpy(
            np.ascontiguousarray(high_patch)
        ).float().unsqueeze(0)

        return low_tensor, high_tensor


if __name__ == "__main__":
    dataset_folder = (
        Path.home()
        / "Downloads"
        / "3ddata_sim"
        / "3ddata_sim"
    )

    dataset = SmokePatchDataset(dataset_folder)

    low_patch, high_patch = dataset[0]

    print("Number of training samples:", len(dataset))
    print("Low patch shape:", low_patch.shape)
    print("High patch shape:", high_patch.shape)
    print("Low minimum:", low_patch.min().item())
    print("Low maximum:", low_patch.max().item())
    print("High minimum:", high_patch.min().item())
    print("High maximum:", high_patch.max().item())