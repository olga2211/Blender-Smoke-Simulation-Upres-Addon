import os
import subprocess
from pathlib import Path

import bpy
from bpy.props import PointerProperty

from .properties import SmokeUpresProperties
from .panels import SMOKEUPRES_PT_panel


class SMOKEUPRES_OT_run(bpy.types.Operator):
    bl_idname = "smokeupres.run"
    bl_label = "Run GAN Upscaling"

    def execute(self, context):
        settings = context.scene.smokeupres_settings

        project_folder = Path(
            bpy.path.abspath("//")
        ).resolve()

        python_executable = bpy.path.abspath(
            bpy.context.scene.smokeupres_settings.python_executable
        )

        input_folder = Path(
            os.path.expanduser(settings.input_simulation)
        ).resolve()

        checkpoint = Path(
            bpy.path.abspath(settings.checkpoint)
        ).resolve()

        simulation_name = input_folder.name

        uni_output = (
            project_folder
            / "cache"
            / "gan_output"
            / simulation_name
        )

        vdb_output = (
            project_folder
            / "cache"
            / "gan_vdb"
            / simulation_name
        )

        inference_script = (
            project_folder
            / "SmokeUpres"
            / "inference_all.py"
        )

        vdb_script = (
            project_folder
            / "SmokeUpres"
            / "vdb_convert_all.py"
        )

        try:
            self.report(
                {"INFO"},
                "Running GAN inference...",
            )

            subprocess.run(
                [
                    str(python_executable),
                    str(inference_script),
                    "--input",
                    str(input_folder),
                    "--output",
                    str(uni_output),
                    "--checkpoint",
                    str(checkpoint),
                ],
                check=True,
            )

            self.report(
                {"INFO"},
                "Converting output to VDB...",
            )

            subprocess.run(
                [
                    bpy.app.binary_path,
                    "--background",
                    "--python",
                    str(vdb_script),
                    "--",
                    "--input",
                    str(uni_output / "data"),
                    "--output",
                    str(vdb_output),
                ],
                check=True,
            )

        except Exception as error:
            self.report(
                {"ERROR"},
                f"Upscaling failed: {error}",
            )
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            "GAN upscaling completed successfully.",
        )

        return {"FINISHED"}


classes = (
    SmokeUpresProperties,
    SMOKEUPRES_OT_run,
    SMOKEUPRES_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.smokeupres_settings = PointerProperty(
        type=SmokeUpresProperties
    )


def unregister():
    del bpy.types.Scene.smokeupres_settings

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()