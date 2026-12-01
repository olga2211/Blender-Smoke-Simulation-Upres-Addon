from pathlib import Path

from uni_reader import iter_density_pairs


dataset_folder = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
)

first_pair = next(iter_density_pairs(dataset_folder))

print("Simulation:", first_pair["simulation"])
print("Frame:", first_pair["frame"])
print("Low shape:", first_pair["low_grid"].shape)
print("High shape:", first_pair["high_grid"].shape)