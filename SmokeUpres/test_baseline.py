from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import SmokePatchDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_folder = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
)

dataset = SmokePatchDataset(
    dataset_folder,
    patches_per_frame=1,
)

total_loss = 0.0
number_of_tests = 10

for index in range(number_of_tests):
    low_patch, high_patch = dataset[index]

    low_patch = low_patch.unsqueeze(0).to(device)
    high_patch = high_patch.unsqueeze(0).to(device)

    interpolated_patch = F.interpolate(
        low_patch,
        size=high_patch.shape[-3:],
        mode="trilinear",
        align_corners=False,
    )

    loss = F.mse_loss(interpolated_patch, high_patch)
    total_loss += loss.item()

    print(f"Patch {index}: MSE = {loss.item():.8f}")

average_loss = total_loss / number_of_tests

print("Device:", device)
print("Average interpolation MSE:", average_loss)