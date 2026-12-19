import bpy
from mathutils import Matrix, Vector

from . import particle_preview
from .. import nif_shader
from ..particles import attributes as particle_attributes, graph, initial, preview, runtime, simulation
from ..particles.presets import ITEMS, PRESETS, builder
from ..particles.shapes import AXES, emitter_of
from ..preferences import Preferences
from ..properties.particle_properties import COLLIDER_TYPES, MODIFIER_TYPES


class ParticleSystemCreate(bpy.types.Operator):
    """Add a particle effect at the 3D cursor"""

    bl_idname = "object.mw_particle_create"
    bl_label = "Add Particle Effect"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.EnumProperty(name="Preset", items=ITEMS, default="DEFAULT")
    capacity: bpy.props.IntProperty(name="Capacity", description="Particle slots in the pool", min=1, max=65535, default=64)
    create_material: bpy.props.BoolProperty(
        name="Create Material",
        description="Add a Morrowind material with alpha blending, ready for a sprite texture",
    )
    preview_camera: bpy.props.BoolProperty(
        name="Preview Camera",
        description="Start the particle preview camera so sprites face this viewport",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode to add a particle system")
            return False
        return True

    def draw(self, context):
        self.layout.prop(self, "preset")
        if self.preset == "DEFAULT":
            self.layout.prop(self, "capacity")
            self.layout.prop(self, "create_material")
        if preview.SUPPORTED:
            self.layout.prop(self, "preview_camera")

    def execute(self, context):
        try:
            builder.create(context, PRESETS[self.preset], capacity=self.capacity, create_material=self.create_material)
        except FileNotFoundError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        if preview.SUPPORTED and self.preview_camera:
            particle_preview.start_camera_for_add(context)
        return {"FINISHED"}

    @staticmethod
    def draw_add_menu(menu, context) -> None:
        menu.layout.separator()
        menu.layout.operator_menu_enum(
            ParticleSystemCreate.bl_idname, "preset", text="Morrowind Particles", icon="PARTICLES"
        )

    @staticmethod
    def register() -> None:
        bpy.types.VIEW3D_MT_add.append(ParticleSystemCreate.draw_add_menu)

    @staticmethod
    def unregister() -> None:
        bpy.types.VIEW3D_MT_add.remove(ParticleSystemCreate.draw_add_menu)


class ParticleDiscardActive(bpy.types.Operator):
    """Discard the particles saved in the source pool. Keep capacity and all emission settings"""

    bl_idname = "object.mw_particle_discard_active"
    bl_label = "Discard Saved Particles"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        if ob is None or context.mode != "OBJECT":
            return False
        prop = ob.mw.particles
        if not prop.controller_present or not prop.num_active:
            return False
        if preview.is_baked(ob):
            cls.poll_message_set("Switch to Live before discarding saved particles")
            return False
        return True

    def execute(self, context):
        ob = graph.particle_object(context)
        initial.discard_active(ob)
        if ob.mw.particles.num_active:
            self.report({"WARNING"}, "The active particle mask is missing or invalid")
            return {"CANCELLED"}
        # A deliberate discard should be visible immediately. Automatic retirement
        # during an ordinary settings edit keeps the current particles in flight.
        if runtime.running(ob):
            runtime.refresh(ob, restart=True)
        return {"FINISHED"}


class ParticleMatchEmissionRange(bpy.types.Operator):
    """Copy the scene start and end frames to emission once, leaving controller timing unchanged"""

    bl_idname = "object.mw_particle_match_emission_range"
    bl_label = "Match Emission to Scene Range"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        return (
            context.mode == "OBJECT" and ob is not None
            and ob.mw.particles.controller_present and not preview.is_baked(ob)
        )

    def execute(self, context):
        prop = graph.particle_object(context).mw.particles
        prop.emit_start_time = context.scene.frame_start
        prop.emit_stop_time = context.scene.frame_end
        return {"FINISHED"}


def _editable_mesh(operator, context):
    ob = graph.editable_particle(context)
    if ob is None or not graph.is_editable(ob.data):
        operator.poll_message_set("Select an editable particle system with a local mesh")
        return False
    return True


class ParticlePoolResize(bpy.types.Operator):
    """Resizing a simulated pool discards its saved particles. Static pools keep the slots that fit"""

    bl_idname = "object.mw_particle_resize_pool"
    bl_label = "Set Max Particles"
    bl_options = {"REGISTER", "UNDO"}

    capacity: bpy.props.IntProperty(
        name="Max Particles",
        description="Maximum number of particles that can be active at once",
        min=0,
        max=65535,
        default=64,
    )

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode to change Max Particles")
            return False
        return _editable_mesh(cls, context)

    def invoke(self, context, event):
        self.capacity = len(graph.particle_object(context).data.vertices)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        ob = graph.particle_object(context)
        mesh = ob.data
        prop = ob.mw.particles
        if preview.SUPPORTED and preview.is_baked(ob):
            self.report({"WARNING"}, "Switch to Live before changing Max Particles")
            return {"CANCELLED"}
        if graph.needs_copy(mesh):
            self.report({"ERROR"}, f"'{ob.name}' shares its mesh '{mesh.name}'. Each particle system needs its own mesh")
            return {"CANCELLED"}
        if mesh.shape_keys is not None:
            self.report({"ERROR"}, f"Cannot change Max Particles while '{ob.name}' has shape keys")
            return {"CANCELLED"}

        count = self.capacity
        try:
            particle_attributes.resize_pool(ob, count)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        prop.num_particles = count
        prop.data_num_active = min(prop.data_num_active, count)
        if prop.controller_present:
            prop.num_active = min(prop.num_active, count)
            prop.particle_record_count = count
            initial.check_edit(ob)
        mask = particle_attributes.active_mask(prop, count)
        particle_attributes.replace_point_attribute(mesh, particle_attributes.ATTRIBUTE_ACTIVE, "BOOLEAN", mask)
        mesh.update()

        if preview.SUPPORTED:
            if not runtime.refresh(ob, restart=True):
                self.report({"WARNING"}, f"Resized, but the preview could not refresh: {prop.preview_problem}")
        return {"FINISHED"}


def _append_effect(operator, context, role, kind):
    """Append an effect node and select only it, or report why it can't be added and return None."""
    try:
        tree = graph.ensure_tree(graph.particle_object(context))
        node = graph.append_effect(tree, role, kind)
    except ValueError as error:
        operator.report({"ERROR"}, str(error))
        return None

    for other in tree.nodes:
        other.select = other == node
    tree.nodes.active = node
    if context.area and context.area.ui_type == graph.TREE:
        # The editor imports the panels, which import from this package, so load it on first use.
        from ..particles import editor

        editor.request_frame()
    return node


def _edit_chain(operator, context, role, direction=None):
    """Remove the effect at the operator's index, or move it by `direction` places along its chain."""
    try:
        tree = graph.ensure_tree(graph.particle_object(context))
        node = graph.effect_at(tree, role, operator.index)
        if direction is None:
            graph.remove_effect(tree, node)
            return {"FINISHED"}
        changed = graph.move_effect(tree, node, direction)
    except ValueError as error:
        operator.report({"ERROR"}, str(error))
        return {"CANCELLED"}
    return {"FINISHED"} if changed else {"CANCELLED"}


class ParticleEnableColors(bpy.types.Operator):
    """Create missing per-particle colors and connect them to the Morrowind material without changing existing keys"""

    bl_idname = "object.mw_particle_enable_colors"
    bl_label = "Set Up Particle Colors"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _editable_mesh(cls, context)

    def execute(self, context):
        try:
            nif_shader.enable_particle_colors(graph.particle_object(context))
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def _emitter_in_pool(context, ob):
    """Snapshot the emitter widget in the local space used by forces and colliders."""
    from ..particles import widgets

    if ob.mw.particles.emitter:
        try:
            world = widgets.pool_world(ob)
            return world.inverted() @ widgets.emitter_world(ob, world)
        except (KeyError, ValueError):
            # Keep Add usable while repairing a missing bone or a singular transform.
            pass
    return Matrix.Identity(4)


class ParticleModifierAdd(bpy.types.Operator):
    bl_idname = "object.mw_particle_modifier_add"
    bl_label = "Add Particle Modifier"
    bl_options = {"REGISTER", "UNDO"}

    modifier_type: bpy.props.EnumProperty(name="Type", items=MODIFIER_TYPES)

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        ob = graph.particle_object(context)
        prop = ob.mw.particles
        # Setting up the colors fails on a bad color attribute, so check it before the node is added.
        if self.modifier_type == "NiParticleColorModifier":
            if not graph.is_editable(ob.data):
                self.report({"ERROR"}, "Make the particle mesh local before adding colors")
                return {"CANCELLED"}
            if problem := particle_attributes.source_problem(ob.data, particle_attributes.ATTRIBUTE_COLOR):
                self.report({"ERROR"}, problem)
                return {"CANCELLED"}
        node = _append_effect(self, context, "modifiers", self.modifier_type)
        if node is None:
            return {"CANCELLED"}

        item = node.modifier
        scale = Preferences.from_context(context).scale_correction
        fps = context.scene.render.fps
        if self.modifier_type == "NiGravity":
            # A planar force needs a nonzero direction.
            item.strength = 100.0 * scale
            item.direction = (0.0, 0.0, -1.0)
            item.position = _emitter_in_pool(context, ob).translation
        elif self.modifier_type == "NiParticleGrowFade":
            # Leave the middle 40% of the lifetime at full size.
            life = prop.lifespan if prop.lifespan > 0 else fps
            item.grow_time = 0.2 * life
            item.fade_time = 0.4 * life
        elif self.modifier_type == "NiParticleColorModifier":
            nif_shader.enable_particle_colors(ob)
            # Fade out from Initial Color. Key times are fractions of a particle's lifetime.
            start = item.color_keys.add()
            start.color = prop.initial_color
            end = item.color_keys.add()
            end.time = 1.0
            end.color = (*prop.initial_color[:3], 0.0)
        elif self.modifier_type == "NiParticleBomb":
            # Let particles build up for half a second, or half the available emission window.
            low, high = prop.controller_range(context.scene)
            start = max(prop.emit_start_time, low)
            stop = min(prop.emit_stop_time, high)
            item.start_time = start + 0.5 * min(fps, max(0, stop - start))
            item.duration = 0.5 * fps
            item.delta_v = 800.0 * scale
            item.position = _emitter_in_pool(context, ob).translation
            item.direction = (0.0, 0.0, 1.0)
            item.bomb_decay = 100.0 * scale  # Ready for Linear or Exponential falloff.
        return {"FINISHED"}


class ParticleModifierRemove(bpy.types.Operator):
    bl_idname = "object.mw_particle_modifier_remove"
    bl_label = "Remove Particle Modifier"
    bl_options = {"REGISTER", "UNDO"}

    index: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        return _edit_chain(self, context, "modifiers")


class ParticleModifierMove(bpy.types.Operator):
    bl_idname = "object.mw_particle_modifier_move"
    bl_label = "Move Particle Modifier"
    bl_options = {"REGISTER", "UNDO"}

    index: bpy.props.IntProperty()
    direction: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        return _edit_chain(self, context, "modifiers", self.direction)


class ParticleColliderAdd(bpy.types.Operator):
    bl_idname = "object.mw_particle_collider_add"
    bl_label = "Add Particle Collider"
    bl_options = {"REGISTER", "UNDO"}

    collider_type: bpy.props.EnumProperty(name="Type", items=COLLIDER_TYPES)

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        node = _append_effect(self, context, "colliders", self.collider_type)
        if node is None:
            return {"CANCELLED"}

        ob = graph.particle_object(context)
        prop = ob.mw.particles
        scale = Preferences.from_context(context).scale_correction
        relative = _emitter_in_pool(context, ob)
        # Put the first contact halfway along the nominal flight, ignoring spread and forces.
        try:
            velocity = relative.to_3x3() @ emitter_of(prop).direction * abs(prop.speed)
        except ValueError:
            velocity = Vector()
        half_life = 0.5 * max(0, prop.lifespan) / context.scene.render.fps
        contact = relative.translation + velocity * half_life
        direction = velocity.normalized()

        item = node.collider
        item.bounce = 0.8
        if self.collider_type == "NiPlanarCollider":
            normal = direction if direction.length else AXES[2]
            rotation = AXES[2].rotation_difference(normal)
            item.position = contact
            item.normal = normal
            item.distance = normal.dot(contact)
            item.x_axis = rotation @ AXES[0]
            item.y_axis = rotation @ AXES[1]
            # Width and Height are raw NIF extents, so each side spans about 141 game units.
            item.width = item.height = 100.0 * scale
        elif self.collider_type == "NiSphericalCollider":
            item.radius = 25.0 * scale
            item.position = contact + direction * item.radius
        return {"FINISHED"}


class ParticleColliderRemove(bpy.types.Operator):
    bl_idname = "object.mw_particle_collider_remove"
    bl_label = "Remove Particle Collider"
    bl_options = {"REGISTER", "UNDO"}

    index: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        return _edit_chain(self, context, "colliders")


class ParticleColliderMove(bpy.types.Operator):
    bl_idname = "object.mw_particle_collider_move"
    bl_label = "Move Particle Collider"
    bl_options = {"REGISTER", "UNDO"}

    index: bpy.props.IntProperty()
    direction: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        return _edit_chain(self, context, "colliders", self.direction)


def _color_node(operator, context):
    """Find the color modifier node by the operator's node name, or else by its index in the modifier chain.

    Reports why and returns None when there is no such node.
    """
    try:
        tree = graph.ensure_tree(graph.particle_object(context))
        # Only an index lookup reads the chain. A node found by name may be disconnected or bypassed and is still editable.
        modifiers = [] if operator.node_name else graph.paths(tree)["modifiers"]
    except ValueError as error:
        operator.report({"ERROR"}, str(error))
        return None

    if operator.node_name:
        node = tree.nodes.get(operator.node_name)
        if node is None or node.bl_idname != graph.NODE or node.role != "modifiers":
            operator.report({"ERROR"}, f"No particle modifier named {operator.node_name}")
            return None
    elif 0 <= operator.modifier_index < len(modifiers):
        node = modifiers[operator.modifier_index]
    else:
        operator.report({"ERROR"}, f"No particle modifier exists at index {operator.modifier_index}")
        return None

    if node.modifier.modifier_type != "NiParticleColorModifier":
        operator.report({"ERROR"}, f"{node.name} is not a color modifier")
        return None
    return node


class ParticleColorKeyAdd(bpy.types.Operator):
    """Add a color key at the start or end of the lifetime, or else halfway through the last span"""

    bl_idname = "object.mw_particle_color_key_add"
    bl_label = "Add Color Key"
    bl_options = {"REGISTER", "UNDO"}

    node_name: bpy.props.StringProperty(options={"SKIP_SAVE"})
    modifier_index: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        node = _color_node(self, context)
        if node is None:
            return {"CANCELLED"}
        item = node.modifier

        # Key times must increase, so each new key goes where it keeps them in order.
        # Copy colors into tuples, because adding a key can move the existing keys in memory.
        keys = item.color_keys
        index = len(keys)
        if not keys:
            time = 0.0
            color = tuple(graph.particle_object(context).mw.particles.initial_color)
        elif len(keys) == 1:
            color = tuple(keys[0].color)
            if keys[0].time < 1.0:
                time = 1.0
            else:
                time = 0.0
                index = 0
        else:
            # Times are lifetime fractions, so split the last span rather than extend past the end.
            before, after = keys[-2], keys[-1]
            time = 0.5 * (before.time + after.time)
            color = tuple(0.5 * (a + b) for a, b in zip(before.color, after.color))
            index = len(keys) - 1

        key = keys.add()
        key.time = time
        key.color = color
        keys.move(len(keys) - 1, index)
        return {"FINISHED"}


class ParticleColorKeyRemove(bpy.types.Operator):
    """Remove this color key"""

    bl_idname = "object.mw_particle_color_key_remove"
    bl_label = "Remove Color Key"
    bl_options = {"REGISTER", "UNDO"}

    node_name: bpy.props.StringProperty(options={"SKIP_SAVE"})
    modifier_index: bpy.props.IntProperty()
    key_index: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None

    def execute(self, context):
        node = _color_node(self, context)
        if node is None:
            return {"CANCELLED"}
        keys = node.modifier.color_keys
        if not 0 <= self.key_index < len(keys):
            self.report({"ERROR"}, f"{node.name} has no key at index {self.key_index}")
            return {"CANCELLED"}
        if len(keys) == 1:
            self.report({"ERROR"}, "Keep at least one color key or remove the modifier")
            return {"CANCELLED"}
        keys.remove(self.key_index)
        return {"FINISHED"}


class ParticleClearImportProblem(bpy.types.Operator):
    """Clear retained import error flags so the particle system can simulate and export"""

    bl_idname = "object.mw_particle_clear_import_problem"
    bl_label = "Ignore Import Problems"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        return ob is not None and bool(ob.mw.particles.import_problem)

    def execute(self, context):
        ob = graph.particle_object(context)
        ob.mw.particles.import_problem = ""
        if preview.SUPPORTED and not preview.is_baked(ob):
            runtime.refresh(ob, restart=True)
        return {"FINISHED"}


class ParticleCreateEmitter(bpy.types.Operator):
    """Create a new Empty emitter for this particle system"""

    bl_idname = "object.mw_particle_create_emitter"
    bl_label = "Create Emitter"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode to create an emitter")
            return False
        ob = graph.editable_particle(context)
        return ob is not None and ob.mw.particles.controller_present

    def execute(self, context):
        ob = graph.particle_object(context)
        scale = Preferences.from_context(context).scale_correction
        collection = ob.users_collection[0] if ob.users_collection else context.view_layer.active_layer_collection.collection
        emitter = builder.new_empty(f"{ob.name} Emitter", collection, ob.parent, 10.0 * scale)
        emitter.location = ob.location
        ob.mw.particles.emitter = emitter
        if preview.SUPPORTED:
            context.view_layer.update()
            if not preview.is_baked(ob):
                runtime.refresh(ob, restart=True)
        return {"FINISHED"}


class ParticleMarkAnimated(bpy.types.Operator):
    """Enable the Animated flag on the nearest NiBSAnimationNode or NiBSParticleNode ancestor"""

    bl_idname = "object.mw_particle_mark_animated"
    bl_label = "Mark Ancestor Animated"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        if ob is None or not simulation.needs_animated_root(ob):
            return False
        if not graph.is_editable(simulation.animation_roots(ob)[0]):
            cls.poll_message_set("Make the animation root local before editing")
            return False
        return True

    def execute(self, context):
        ob = graph.particle_object(context)
        nearest = simulation.animation_roots(ob)[0]  # poll found at least one
        nearest.mw.flag_animated = True
        return {"FINISHED"}
