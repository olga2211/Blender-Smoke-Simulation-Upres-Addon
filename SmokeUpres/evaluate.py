from pathlib import Path

import torch
import torch.nn.functional as F

from dataset import SmokePatchDataset
from GAN import Generator


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_folder = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
)

checkpoint_path = (
    Path(__file__).resolve().parent.parent
    / "checkpoints"
    / "gan_residual_100000.pt"
)

#2 simulations × 120 frames × 1 patch = 240 patches
#change number of patches to increase quantity
# might fix this later
dataset = SmokePatchDataset(
    dataset_folder,
    patches_per_frame=417,
    simulation_ids=range(18, 20),
)

generator = Generator().to(device)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
)

generator.load_state_dict(checkpoint["generator"])
generator.eval()

total_gan_mse = 0.0
total_interpolation_mse = 0.0


number_of_tests = len(dataset)

if number_of_tests == 0:
    raise RuntimeError("The evaluation dataset contains no patches.")

print(f"Evaluating {number_of_tests} available patches")

with torch.no_grad():
    for index in range(number_of_tests):
        low_patch, high_patch = dataset[index]

        low_patch = low_patch.unsqueeze(0).to(device)
        high_patch = high_patch.unsqueeze(0).to(device)

        generated_patch = generator(low_patch)

        interpolated_patch = F.interpolate(
            low_patch,
            size=high_patch.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )

        gan_mse = F.mse_loss(
            generated_patch,
            high_patch,
        ).item()

        interpolation_mse = F.mse_loss(
            interpolated_patch,
            high_patch,
        ).item()

        total_gan_mse += gan_mse
        total_interpolation_mse += interpolation_mse

        print(
            f"Patch {index}: "
            f"GAN MSE = {gan_mse:.6f}, "
            f"Interpolation MSE = {interpolation_mse:.6f}"
        )
        
        if (index + 1) % 100 == 0:
            print(
                f"Partial GAN MSE: "
                f"{total_gan_mse / (index + 1):.6f}"
            )
            print(
                f"Partial interpolation MSE: "
                f"{total_interpolation_mse / (index + 1):.6f}"
            )

average_gan_mse = total_gan_mse / number_of_tests
average_interpolation_mse = (
    total_interpolation_mse / number_of_tests
)

print("\nAverage GAN MSE:", average_gan_mse)
print("Average interpolation MSE:", average_interpolation_mse)