"""Node bodies edit the retained NIF properties directly, including nested color keys."""

import bpy

from .. import nif_shader
from ..particles import attributes, graph, preview, runtime


def draw_emitter(layout, particles):
    layout.prop(particles, "emitter", text="")
    emitter = particles.emitter
    if emitter and emitter.type == "ARMATURE":
        layout.prop_search(particles, "emitter_bone", emitter.data, "bones", text="Bone")
    elif particles.emitter_bone:
        # A bone name kept from an earlier armature emitter blocks export. Show it so it can be cleared.
        layout.prop(particles, "emitter_bone", text="Bone")
    if particles.controller_type == "NiBSPArrayController":
        _property_column(layout).prop(particles, "flag_array_emission")

    column = layout.column(align=True)
    column.prop(particles, "emitter_width", text="Width")
    column.prop(particles, "emitter_height", text="Height")
    column.prop(particles, "emitter_depth", text="Depth")

    value_fraction = 0.58
    column = layout.column(align=True)
    header = column.box()
    header.scale_y = 0.8
    split = header.split(factor=value_fraction, align=True)
    left = split.row(align=True)
    left.separator(factor=1.5)
    left.label(text="Velocity")
    right = split.row(align=True)
    right.alignment = "CENTER"
    right.label(text="Variation")

    for label, value, variation in (
        ("Speed", "speed", "speed_variation"),
        ("Tilt", "declination_angle", "declination_variation"),
        ("Planar", "planar_angle", "planar_angle_variation"),
    ):
        row = column.split(factor=value_fraction, align=True)
        row.prop(particles, value, text=label)
        row.prop(particles, variation, text="")


def draw_timing(layout, node, particles, scene):
    if not graph.timing_connected(node.id_data):
        layout.label(text="Using default timing", icon="INFO")
    locked = particles.use_scene_range
    column = layout.column(align=True)
    label = f"Scene Range · {scene.frame_start} – {scene.frame_end}" if locked else "Use Scene Range"
    column.prop(particles, "use_scene_range", text=label, icon="LOCKED" if locked else "UNLOCKED", toggle=True)
    if not locked:
        column.prop(particles, "start_time")
        column.prop(particles, "stop_time")

    column = layout.column(align=True)
    summary = _section_header(column, node, "show_playback")
    _checkbox(summary, particles, "flag_active")
    if node.show_playback:
        column.prop(particles, "frequency")
        column.prop(particles, "phase")
        _property_column(layout).prop(particles, "flag_cycle")

    column = layout.column(align=True)
    _section_header(column, node, "show_timing_advanced")
    if node.show_timing_advanced:
        settings = column.box().column(align=True)
        _checkbox(settings.row(align=True), particles, "flag_start_zero")
        _checkbox(settings.row(align=True), particles, "reset_particle_system", "Reset on Rewind")
        _checkbox(settings.row(align=True), particles, "static_bound")


def _section_header(column, node, name):
    # Native node panels require a C++ socket declaration. Keep foldouts on the node.
    header = column.box()
    header.scale_y = 0.8
    row = header.row(align=True)
    title = row.row(align=True)
    title.alignment = "LEFT"
    icon = "TRIA_DOWN" if getattr(node, name) else "TRIA_RIGHT"
    title.prop(node, name, icon=icon, emboss=False)
    summary = row.row(align=True)
    summary.alignment = "RIGHT"
    return summary


def draw_particles(layout, node, ob):
    particles = ob.mw.particles
    count = len(ob.data.vertices)
    row = layout.row(align=True)
    row.operator_context = "INVOKE_DEFAULT"
    row.operator("object.mw_particle_resize_pool", text=f"Max Particles · {count}", icon="ARROW_LEFTRIGHT")
    if not particles.controller_present:
        layout.prop(particles, "particle_radius")
        return
    if particles.num_active:
        row.operator("object.mw_particle_discard_active", text="", icon="TRASH")

    column = layout.column(align=True)
    summary = _section_header(column, node, "show_emission")
    if node.show_emission:
        summary.operator("object.mw_particle_match_emission_range", text="", icon="PREVIEW_RANGE", emboss=False)
        emission = _property_column(column)
        emission.prop(particles, "emit_start_time", text="Frame Start")
        emission.prop(particles, "emit_stop_time", text="End")
        row = emission.row(heading="Rate (/s)", align=True)
        row.prop(particles, "use_birth_rate", text="")
        if not particles.use_birth_rate and particles.preview_birth_rate < 0:
            row.label(text="Invalid interval", icon="ERROR")
        else:
            value = row.row(align=True)
            value.enabled = particles.use_birth_rate
            value.prop(particles, "birth_rate" if particles.use_birth_rate else "preview_birth_rate", text="")
            if particles.use_birth_rate and particles.birth_rate == 0:
                column.label(text="First birth only", icon="INFO")
    else:
        summary.label(text=f"{particles.emit_start_time:g} – {particles.emit_stop_time:g}")

    column = layout.column(align=True)
    summary = _section_header(column, node, "show_lifetime")
    if node.show_lifetime:
        column.prop(particles, "lifespan")
        column.prop(particles, "lifespan_variation")
    else:
        life = particles.lifespan
        summary.label(text="1 frame" if life == 1 else f"{life:g} frames")

    column = layout.column(align=True)
    summary = _section_header(column, node, "show_appearance")
    if node.show_appearance:
        column.prop(particles, "initial_size")
        _property_column(layout).prop(particles, "initial_color", text="Color")
    else:
        summary.prop(particles, "initial_color", text="")

    column = layout.column(align=True)
    summary = _section_header(column, node, "show_spawn_settings")
    summary.prop(particles, "spawn_on_death", text="")
    if node.show_spawn_settings:
        settings = column.column(align=True)
        settings.active = particles.spawn_on_death
        settings.prop(particles, "spawn_generations", text="Generations")
        settings.prop(particles, "spawn_percentage", text="Chance")
        settings.prop(particles, "spawn_multiplier", text="Multiplier")
        settings.prop(particles, "spawned_speed_chaos", text="Speed Chaos")
        settings.prop(particles, "spawned_direction_chaos", text="Direction Chaos")


def _draw_chain_status(layout, node):
    try:
        chain = graph.paths(node.id_data)[node.role]
    except ValueError:
        layout.label(text="Check particle links", icon="ERROR")
        return
    if node not in chain:
        layout.label(text="Disconnected", icon="UNLINKED")
    elif node.mute:
        layout.label(text="Bypassed", icon="HIDE_ON")


def draw_modifier(layout, node, ob):
    _draw_chain_status(layout, node)
    modifier = node.modifier
    kind = modifier.modifier_type
    if kind == "NiParticleColorModifier":
        material = nif_shader.particle_material(ob)
        if attributes.ATTRIBUTE_COLOR not in ob.data.attributes or (material and not material.uses_particle_colors):
            layout.operator("object.mw_particle_enable_colors", icon="COLOR")
        elif ob.active_material and material is None:
            layout.label(text=f"Shader needs {attributes.ATTRIBUTE_COLOR}", icon="INFO")
        row = layout.row()
        keys = len(modifier.color_keys)
        row.label(text="1 linear color key" if keys == 1 else f"{keys} linear color keys")
        row.operator("object.mw_particle_color_key_add", text="", icon="ADD").node_name = node.name
        for key_index, key in enumerate(modifier.color_keys):
            row = layout.row(align=True)
            row.prop(key, "time")
            row.prop(key, "color", text="")
            if keys > 1:
                remove = row.operator("object.mw_particle_color_key_remove", text="", icon="X")
                remove.node_name, remove.key_index = node.name, key_index
    elif kind == "NiParticleGrowFade":
        column = layout.column(align=True)
        column.prop(modifier, "grow_time")
        column.prop(modifier, "fade_time")
    elif kind == "NiGravity":
        _property_column(layout).prop(modifier, "force_type", text="Force")
        column = layout.column(align=True)
        column.prop(modifier, "strength")
        column.prop(modifier, "gravity_decay")
        draw_vector(layout, modifier, "position")
        if modifier.force_type == "FORCE_PLANAR":
            draw_vector(layout, modifier, "direction")
    elif kind == "NiParticleBomb":
        modes = layout.column(align=True)
        choices = _property_column(modes)
        choices.prop(modifier, "symmetry_type")
        choices.prop(modifier, "decay_type", text="Decay")
        if modifier.decay_type != "NONE":
            modes.prop(modifier, "bomb_decay")
            if modifier.bomb_decay <= 0:
                modes.label(text="Omitted on export", icon="INFO")
        column = layout.column(align=True)
        column.prop(modifier, "start_time")
        column.prop(modifier, "duration")
        column.prop(modifier, "delta_v")
        draw_vector(layout, modifier, "position")
        if modifier.symmetry_type != "SPHERICAL":  # Spherical has no axis
            draw_vector(layout, modifier, "direction")


def draw_collider(layout, node):
    _draw_chain_status(layout, node)
    collider = node.collider
    row = layout.row()
    row.operator_context = "INVOKE_DEFAULT"
    row.operator("node.mw_particle_fit_collider", icon="EYEDROPPER").node_name = node.name
    layout.prop(collider, "bounce")
    if collider.collider_type == "NiSphericalCollider":
        layout.prop(collider, "radius")
        draw_vector(layout, collider, "position")
    elif collider.collider_type == "NiPlanarCollider":
        if node.plane_frame() is None:
            layout.label(text="Check plane geometry", icon="ERROR")
        else:
            column = layout.column(align=True)
            column.prop(node, "plane_spans", index=0, text="Width")
            column.prop(node, "plane_spans", index=1, text="Height")
            draw_vector(layout, node, "plane_center")
        raw = layout.column(align=True)
        _section_header(raw, node, "show_plane_fields")
        if node.show_plane_fields:
            raw.prop(collider, "width")
            raw.prop(collider, "height")
            raw.prop(collider, "distance")
            for name in ("position", "x_axis", "y_axis", "normal"):
                draw_vector(layout, collider, name)


def _property_column(layout):
    column = layout.column(align=True)
    column.use_property_split = True
    column.use_property_decorate = False
    return column


def _checkbox(row, item, name, label=None):
    # Keep the label clickable and allow it to use the full width left of the checkbox.
    row.alignment = "RIGHT"
    row.prop(item, name, text=label or item.bl_rna.properties[name].name, toggle=True, emboss=False)
    row.prop(item, name, text="")


def draw_vector(layout, item, name, label=None):
    column = layout.column(align=True)
    column.label(text=label or item.bl_rna.properties[name].name)
    for index, axis in enumerate("XYZ"):
        column.prop(item, name, index=index, text=axis)


def draw_preview_controls(layout, ob, *, compact=False):
    if not preview.SUPPORTED:
        return
    row = layout.row(align=True)
    if preview.is_baked(ob):
        row.operator("object.mw_particle_switch_live", icon="RECOVER_LAST")
    elif runtime.requested(ob):
        row.operator("object.mw_particle_restart", text="Restart", icon="FILE_REFRESH")
    else:
        row.operator("object.mw_particle_preview_refresh", text="Refresh", icon="FILE_REFRESH")
    if not compact:
        draw_preview_camera(row)


def draw_preview_camera(row, *, compact=False):
    in_camera = bpy.ops.view3d.mw_particle_preview_leave.poll()
    camera = "view3d.mw_particle_preview_leave" if in_camera else "view3d.mw_particle_preview_enter"
    row.operator(camera, text="" if compact else "Camera", icon="CAMERA_DATA", depress=in_camera)
