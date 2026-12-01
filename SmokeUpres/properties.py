import bpy
from bpy.props import StringProperty


class SmokeUpresProperties(bpy.types.PropertyGroup):
    python_executable: StringProperty(
        name="Python",
        description="Python environment containing PyTorch",
        subtype="FILE_PATH",
        default="~/smokeupres-env/bin/python",
    )

    input_simulation: StringProperty(
        name="Input Simulation",
        description="Folder containing density_low_*.uni files",
        subtype="DIR_PATH",
        default="~/Downloads/3ddata_sim/3ddata_sim/simulation_0018",
    )

    checkpoint: StringProperty(
        name="Checkpoint",
        description="Trained GAN checkpoint",
        subtype="FILE_PATH",
        default="//checkpoints/gan_residual_500.pt",
    )