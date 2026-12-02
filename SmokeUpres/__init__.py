import os
import subprocess
from pathlib import Path

import bpy
from bpy.props import PointerProperty

from .properties import SmokeUpresProperties
from .panels import SMOKEUPRES_PT_panel


def resolve_path(value):
    """Resolve ~ paths, Blender-relative paths, and absolute paths."""
    expanded_path = os.path.expanduser(str(value))
    blender_path = bpy.path.abspath(expanded_path)
    return Path(blender_path).resolve()


def run_command(command, project_folder):
    """Run a command and show its full error output if it fails."""
    result = subprocess.run(
        command,
        cwd=str(project_folder),
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        details = (
            result.stderr.strip()
            or result.stdout.strip()
            or "No error output was produced."
        )

        raise RuntimeError(
            f"Process exited with code {result.returncode}:\n"
            f"{details[-3000:]}"
        )

    return result


class SMOKEUPRES_OT_run(bpy.types.Operator):
    bl_idname = "smokeupres.run"
    bl_label = "Run GAN Upscaling"

    def execute(self, context):
        settings = context.scene.smokeupres_settings

        project_folder = resolve_path("//")

        python_executable = resolve_path(
            settings.python_executable
        )

        input_folder = resolve_path(
            settings.input_simulation
        )

        checkpoint = resolve_path(
            settings.checkpoint
        )

        if not python_executable.is_file():
            self.report(
                {"ERROR"},
                f"Python executable not found:\n{python_executable}",
            )
            return {"CANCELLED"}

        if not input_folder.is_dir():
            self.report(
                {"ERROR"},
                f"Input simulation folder not found:\n{input_folder}",
            )
            return {"CANCELLED"}

        if not checkpoint.is_file():
            self.report(
                {"ERROR"},
                f"Checkpoint not found:\n{checkpoint}",
            )
            return {"CANCELLED"}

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

        if not inference_script.is_file():
            self.report(
                {"ERROR"},
                f"Inference script not found:\n{inference_script}",
            )
            return {"CANCELLED"}

        if not vdb_script.is_file():
            self.report(
                {"ERROR"},
                f"VDB conversion script not found:\n{vdb_script}",
            )
            return {"CANCELLED"}

        try:
            self.report(
                {"INFO"},
                "Running GAN inference...",
            )

            inference_command = [
                str(python_executable),
                str(inference_script),
                "--input",
                str(input_folder),
                "--output",
                str(uni_output),
                "--checkpoint",
                str(checkpoint),
            ]

            run_command(
                inference_command,
                project_folder,
            )

            self.report(
                {"INFO"},
                "Converting output to VDB...",
            )

            vdb_command = [
                bpy.app.binary_path,
                "--background",
                "--python",
                str(vdb_script),
                "--",
                "--input",
                str(uni_output / "data"),
                "--output",
                str(vdb_output),
            ]

            run_command(
                vdb_command,
                project_folder,
            )

        except Exception as error:
            self.report(
                {"ERROR"},
                f"Upscaling failed:\n{error}",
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