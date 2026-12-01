# SmokeUpres

SmokeUpres is a Blender add-on and PyTorch GAN pipeline for increasing the resolution of Mantaflow smoke simulations.

The pipeline takes a low-resolution smoke simulation, runs it through a trained residual GAN, writes high-resolution `.uni` files, converts them to OpenVDB, and displays the result as an animated volume in Blender.

## Requirements

- Blender 5.2 or newer
- Python 3.12
- NVIDIA GPU with CUDA support recommended
- The separately distributed `3ddata_sim` dataset
- The trained checkpoint `gan_residual_500.pt`

## Project layout

```text
SmokeUpres/
    GAN.py
    dataset.py
    inference.py
    inference_all.py
    uni_reader.py
    uni_writer.py
    vdb_writer.py
    vdb_convert_all.py
    __init__.py
    panels.py
    properties.py
cache/
checkpoints/
```

The dataset and checkpoint are not stored in GitHub because of their size.

## Python environment

Create and activate the environment:

```bash
python3 -m venv ~/smokeupres-env
source ~/smokeupres-env/bin/activate
```

Install the required packages using the PyTorch installation appropriate for the computer's CUDA version. Verify the installation with:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The second line should print `True` when CUDA is available.

## Dataset

Download the dataset separately and extract it so that a simulation folder contains files such as:

```text
simulation_0018/
    density_low_0000.uni
    density_high_0000.uni
    velocity_low_0000.uni
    description.json
```

The add-on input path should point to the individual simulation folder, for example:

```text
/path/to/3ddata_sim/3ddata_sim/simulation_0018
```

## Checkpoint

Place the trained checkpoint in the project's `checkpoints` folder, or select its absolute path in the add-on:

```text
checkpoints/gan_residual_500.pt
```

## Run the Python pipeline

From the project root:

```bash
source ~/smokeupres-env/bin/activate
python SmokeUpres/inference_all.py \
  --input /path/to/3ddata_sim/3ddata_sim/simulation_0018 \
  --output cache/gan_output/simulation_0018 \
  --checkpoint checkpoints/gan_residual_500.pt
```

The generated high-resolution Mantaflow files are written to:

```text
cache/gan_output/simulation_0018/data/
```

## Convert output to VDB

Use Blender 5.2.5 because it includes the required OpenVDB Python module:

```bash
/path/to/blender-5.2.5-linux-x64/blender \
  --background \
  --python SmokeUpres/vdb_convert_all.py \
  -- \
  --input cache/gan_output/simulation_0018/data \
  --output cache/gan_vdb/simulation_0018
```

The VDB sequence is written to:

```text
cache/gan_vdb/simulation_0018/
```

## Install the Blender add-on

Build the ZIP from inside the `SmokeUpres` folder so that `__init__.py` and `blender_manifest.toml` are at the ZIP root:

```bash
cd SmokeUpres
zip -r ../SmokeUpres_addon.zip . -x "*/__pycache__/*"
```

In Blender:

1. Open **Edit → Preferences → Get Extensions**.
2. Open the menu and choose **Install from Disk**.
3. Select `SmokeUpres_addon.zip`.
4. Enable the add-on.
5. Move the mouse over the 3D Viewport and press `N`.
6. Open the **SmokeUpres** tab.
7. Enter absolute paths for Python, the input simulation, and the checkpoint.
8. Click **Run GAN Upscaling**.

Absolute paths are recommended because Blender does not always expand `~` in file properties.

## Verify a completed run

For a 120-frame simulation, these commands should both return `120`:

```bash
find cache/gan_output/simulation_0018/data -name "density_*.uni" | wc -l
find cache/gan_vdb/simulation_0018 -name "*.vdb" | wc -l
```

## Import the VDB sequence in Blender

1. In the 3D Viewport, press `Shift + A`.
2. Choose **Volume → OpenVDB**.
3. Select the first generated `.vdb` file.
4. Select the imported volume object.
5. Open **Volume Properties**.
6. Enable **Sequence**.
7. Set **Frames** to `120` and **Start** to `1`.
8. Set the timeline to frame `1` and press `Spacebar`.

## Notes

- Do not commit the 15 GB dataset, generated caches, or model checkpoint to GitHub.
- Store the dataset and checkpoint using the team's large-file sharing method.
- The GAN output is evaluated against trilinear interpolation using mean squared error.
- The trained residual GAN previously achieved lower validation MSE than interpolation on the held-out patches.
