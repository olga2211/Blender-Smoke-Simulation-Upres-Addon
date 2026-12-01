import bpy


class SMOKEUPRES_PT_panel(bpy.types.Panel):
    bl_label = "SmokeUpres"
    bl_idname = "SMOKEUPRES_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SmokeUpres"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.smokeupres_settings

        layout.prop(settings, "python_executable")
        layout.prop(settings, "input_simulation")
        layout.prop(settings, "checkpoint")

        layout.separator()
        layout.label(text="GAN upscaling settings")

        layout.separator()
        layout.operator(
            "smokeupres.run",
            text="Run GAN Upscaling",
            icon="PLAY",
        )