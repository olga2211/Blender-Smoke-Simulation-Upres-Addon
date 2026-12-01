import argparse
from pathlib import Path

import numpy as np
import torch

from GAN import Generator
from uni_reader import read_uni_file
from uni_writer import write_uni_file


def main():
    parser = argparse.ArgumentParser(
        description="Upscale a Mantaflow simulation with the trained GAN."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input simulation folder containing density_low_*.uni files.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output cache folder.",
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained GAN checkpoint.",
    )

    args = parser.parse_args()

    input_folder = Path(args.input).expanduser().resolve()
    output_folder = Path(args.output).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()

    output_data_folder = output_folder / "data"
    output_data_folder.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    generator = Generator().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    low_files = sorted(
        input_folder.glob("density_low_*.uni")
    )

    if not low_files:
        raise FileNotFoundError(
            f"No density_low_*.uni files found in {input_folder}"
        )

    print("Device:", device)
    print("Input folder:", input_folder)
    print("Output folder:", output_folder)
    print("Frames:", len(low_files))

    with torch.inference_mode():
        for index, low_file in enumerate(low_files):
            input_frame = int(
                low_file.stem.split("_")[-1]
            )

            # Blender cache frames start at 1.
            output_frame = input_frame + 1

            low_header, low_grid = read_uni_file(low_file)

            low_tensor = torch.from_numpy(
                np.array(
                    low_grid,
                    dtype=np.float32,
                    copy=True,
                )
            ).float().unsqueeze(0).unsqueeze(0).to(device)

            generated_tensor = generator(low_tensor)

            generated_grid = (
                generated_tensor
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            output_file = (
                output_data_folder
                / f"density_{output_frame:04d}.uni"
            )

            write_uni_file(
                output_file,
                generated_grid,
                low_header,
            )

            print(
                f"Processed {index + 1}/{len(low_files)}: "
                f"{output_file.name}"
            )

            del low_tensor
            del generated_tensor
            torch.cuda.empty_cache()

    print("Inference complete.")


if __name__ == "__main__":
    main()