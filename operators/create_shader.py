import bpy


class CreateShader(bpy.types.Operator):
    bl_idname = "material.mw_create_shader"
    bl_options = {"REGISTER", "UNDO"}
    bl_label = "Create Morrowind Shader"
    bl_description = "Convert to (or create) a Morrowind shader"

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None) and (ob.type == "MESH")

    def execute(self, context):
        from .. import nif_shader
        from ..particles import attributes

        ob = context.active_object
        prop = nif_shader.execute(ob)
        if ob.mw.particles.enabled:
            nif_shader.set_particle_depth_defaults(prop)
            # A pool that already has a particle color attribute shows it through the new material.
            if attributes.ATTRIBUTE_COLOR in ob.data.attributes:
                prop.bind_particle_colors()
        return {"FINISHED"}
