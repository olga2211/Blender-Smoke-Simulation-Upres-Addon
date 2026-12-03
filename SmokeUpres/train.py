from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SmokePatchDataset
from GAN import Generator, Discriminator


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_folder = Path(__file__).resolve().parent.parent

dataset_folder = (
    Path.home()
    / "Downloads"
    / "3ddata_sim"
    / "3ddata_sim"
)

checkpoint_folder = project_folder / "checkpoints"
checkpoint_folder.mkdir(exist_ok=True)

dataset = SmokePatchDataset(
    dataset_folder,
    low_patch_size=16,
    scale_factor=4,
    patches_per_frame=800,
    simulation_ids=range(18)
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
)

generator = Generator().to(device)
discriminator = Discriminator().to(device)

generator_optimizer = torch.optim.Adam(
    generator.parameters(),
    lr=0.0002,
    betas=(0.5, 0.999),
)

discriminator_optimizer = torch.optim.Adam(
    discriminator.parameters(),
    lr=0.0002,
    betas=(0.5, 0.999),
)

adversarial_loss = nn.BCEWithLogitsLoss()
reconstruction_loss = nn.L1Loss()

max_batches = 1000

generator.train()
discriminator.train()

for batch_index, (low_patch, high_patch) in enumerate(loader):
    if batch_index >= max_batches:
        break

    low_patch = low_patch.to(device)
    high_patch = high_patch.to(device)

    real_labels = torch.ones((low_patch.size(0), 1), device=device)
    fake_labels = torch.zeros((low_patch.size(0), 1), device=device)

    # Train discriminator
    discriminator_optimizer.zero_grad()

    generated_patch = generator(low_patch)

    real_prediction = discriminator(low_patch, high_patch)
    fake_prediction = discriminator(
        low_patch,
        generated_patch.detach(),
    )

    discriminator_loss = (
        adversarial_loss(real_prediction, real_labels)
        + adversarial_loss(fake_prediction, fake_labels)
    ) * 0.5

    discriminator_loss.backward()
    discriminator_optimizer.step()

    # Train generator
    generator_optimizer.zero_grad()

    generated_patch = generator(low_patch)
    fake_prediction = discriminator(
        low_patch,
        generated_patch,
    )

    generator_adversarial_loss = adversarial_loss(
        fake_prediction,
        real_labels,
    )

    generator_reconstruction_loss = reconstruction_loss(
        generated_patch,
        high_patch,
    )

    generator_loss = (
        generator_adversarial_loss
        + 100.0 * generator_reconstruction_loss
    )

    generator_loss.backward()
    generator_optimizer.step()

    print(
        f"Batch {batch_index + 1}/{max_batches} | "
        f"D loss: {discriminator_loss.item():.6f} | "
        f"G loss: {generator_loss.item():.6f} | "
        f"L1: {generator_reconstruction_loss.item():.6f}"
    )

    # saves a checkpoint every 500 batches
    if (batch_index + 1) % 500 == 0:
        checkpoint_path = (
            checkpoint_folder
            / f"gan_residual_{batch_index + 1}.pt"
        )

        torch.save(
            {
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "generator_optimizer": generator_optimizer.state_dict(),
                "discriminator_optimizer": discriminator_optimizer.state_dict(),
                "batch_index": batch_index + 1,
            },
            checkpoint_path,
        )

        print(f"Saved checkpoint to: {checkpoint_path}")

checkpoint_path = checkpoint_folder / "gan_residual_1000.pt"

torch.save(
    {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "generator_optimizer": generator_optimizer.state_dict(),
        "discriminator_optimizer": discriminator_optimizer.state_dict(),
    },
    checkpoint_path,
)

print("Saved checkpoint to:", checkpoint_path)