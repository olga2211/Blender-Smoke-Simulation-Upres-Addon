#Generative Adversarial Network for upscaling smoke simulations

#DO NOT WORRY ABOUT THIS UNTIL I MAKE TEST DATA

#given the arrays from unireader.py
#make a new array
#output to vdb_writer.py

#making the new array will be through a GAN


import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """
    Upscales a 16³ patch to 64³ while learning a correction
    to the trilinear interpolation baseline.
    """

    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.middle = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.upscale_1 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.upscale_2 = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.residual_output = nn.Conv3d(
            16,
            1,
            kernel_size=3,
            padding=1,
        )

    def forward(self, low_resolution):
        baseline = F.interpolate(
            low_resolution,
            scale_factor=4,
            mode="trilinear",
            align_corners=False,
        )

        x = self.initial(low_resolution)
        x = x + self.middle(x)

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="trilinear",
            align_corners=False,
        )
        x = self.upscale_1(x)

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="trilinear",
            align_corners=False,
        )
        x = self.upscale_2(x)

        residual = 0.25 * torch.tanh(
            self.residual_output(x)
        )

        return torch.clamp(baseline + residual, 0.0, 1.0)


class Discriminator(nn.Module):
    """
    Judges whether a high-resolution patch is realistic,
    conditioned on the corresponding low-resolution patch.
    """

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.output = nn.Linear(128 * 4 * 4 * 4, 1)

    def forward(self, low_resolution, high_resolution):
        upsampled_low = F.interpolate(
            low_resolution,
            size=high_resolution.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )

        combined = torch.cat(
            [upsampled_low, high_resolution],
            dim=1,
        )

        features = self.layers(combined)
        features = features.reshape(features.size(0), -1)

        return self.output(features)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    low = torch.rand(1, 1, 16, 16, 16, device=device)
    high = generator(low)

    prediction = discriminator(low, high)

    print("Device:", device)
    print("Generator output shape:", high.shape)
    print("Discriminator output shape:", prediction.shape)