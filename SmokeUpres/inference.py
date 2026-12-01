from pathlib import Path

import numpy as np
import torch

from uni_reader import read_uni_file
from GAN import Generator

from uni_writer import write_uni_file


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_folder = Path(__file__).resolve().parent.parent

input_file = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
    / "simulation_0018"
    / "density_low_0000.uni"
)

checkpoint_file = project_folder / "checkpoints" / "gan_residual_500.pt"
output_file = project_folder / "cache" / "data" / "density_gan_0000.uni"

low_header, low_grid = read_uni_file(input_file)

print("Input minimum:", low_grid.min())
print("Input maximum:", low_grid.max())

low_tensor = torch.from_numpy(
    np.array(low_grid, dtype=np.float32, copy=True)
).float().unsqueeze(0).unsqueeze(0).to(device)

generator = Generator().to(device)

checkpoint = torch.load(
    checkpoint_file,
    map_location=device,
)

generator.load_state_dict(checkpoint["generator"])
generator.eval()

with torch.no_grad():
    generated_grid = generator(low_tensor)

generated_grid = generated_grid.squeeze().cpu().numpy()

np.save(output_file, generated_grid)

print("Device:", device)
print("Input shape:", low_grid.shape)
print("Generated shape:", generated_grid.shape)
print("Minimum:", generated_grid.min())
print("Maximum:", generated_grid.max())
print("Saved to:", output_file)

write_uni_file(
    output_file,
    generated_grid,
    low_header,
)

target_file = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
    / "simulation_0018"
    / "density_high_0000.uni"
)

_, high_grid = read_uni_file(target_file)

print("Target minimum:", high_grid.min())
print("Target maximum:", high_grid.max())