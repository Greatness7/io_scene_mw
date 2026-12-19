"""Particle display ownership and materials."""

from __future__ import annotations

import json
from typing import Any

import bpy

from .. import nif_shader
from . import attributes, graph, sprites

LIVE_KEY = "mw_live_particle_display"
PREVIEW_MODIFIER_NAME = "Morrowind Particle Preview"
PREVIEW_OWNER_KEY = "mw_particle_preview"
BAKED_KEY = "mw_particle_preview_baked"
STATIC_INPUTS_KEY = "mw_static_inputs"

# Diagnostics recognize this suffix even when the controller type varies.
SOURCE_ONLY_WARNING = "is not simulated. Showing the source pool"

# Older versions can still import, edit and export particles.
SUPPORTED = bpy.app.version >= (4, 5, 0)
VERSION_WARNING = "Particle preview requires Blender 4.5"
SUPPORTS_BONE_INFO = hasattr(bpy.types, "GeometryNodeBoneInfo")


def missing_emitter_error(prop):
    return prop.emitter_problem or "Assign an emitter before refreshing the preview"


def is_baked(source):
    """Leave packed previews in older files intact until explicitly removed."""
    return any(_is_owned(m) and m.node_group.get(BAKED_KEY) for m in source.modifiers)


def attach_static(source) -> None:
    if problems := attributes.source_problems(source.data):
        raise ValueError(problems[0])
    if attributes.ATTRIBUTE_SIZE not in source.data.attributes:
        raise ValueError("Source pool is missing particle sizes")

    if source.mw.particles.controller_present:
        # A missing extension can leave a controller on the static fallback path.
        graph.active_effects(source)

    display = sprites.attach_static(source, PREVIEW_MODIFIER_NAME, ensure_sprite_material(source))
    display.node_group[PREVIEW_OWNER_KEY] = 1
    display.node_group[STATIC_INPUTS_KEY] = static_inputs(source)


def static_inputs(source):
    # Positions, sizes, colours and the active mask are fields on the source mesh.
    material = source.active_material
    return json.dumps(
        (
            len(source.data.vertices),
            source.mw.particles.particle_radius,
            attributes.ATTRIBUTE_COLOR in source.data.attributes,
            material.name_full if material else None,
        )
    )


def ensure_sprite_material(bl_object: Any):
    """Show colors on untextured pools without adding a material to their NIF."""
    if bl_object.active_material is not None or attributes.ATTRIBUTE_COLOR not in bl_object.data.attributes:
        return bl_object.active_material
    for material in bpy.data.materials:
        if not material.library and material.get(PREVIEW_OWNER_KEY):
            return material
    material: Any = nif_shader.create_material("MW Particle Preview")
    material[PREVIEW_OWNER_KEY] = True
    material.mw.bind_particle_colors()
    material.mw.use_alpha_blend = True
    return material


def _is_owned(modifier: Any) -> bool:
    tree = modifier.node_group if modifier.type == "NODES" else None
    return tree is not None and bool(tree.get(PREVIEW_OWNER_KEY))


def owned_modifier(bl_object: Any) -> Any:
    return next((modifier for modifier in bl_object.modifiers if _is_owned(modifier)), None)


def remove_owned(bl_object: Any) -> None:
    # A fresh duplicate can inherit a live display without owning its session.
    # Detach its modifier and leave any tree still used by the original alone.
    trees = set()
    for modifier in list(bl_object.modifiers):
        if _is_owned(modifier):
            trees.add(modifier.node_group)
            bl_object.modifiers.remove(modifier)
    for tree in trees:
        sprites.remove_tree(tree)


def base_radius(prop: Any, timing: graph.Timing | None) -> float:
    # An active simulated controller replaces the serialized radius with its initial size.
    if timing is not None and timing.controller_flags & graph.ACTIVE_FLAG:
        return prop.initial_size
    return prop.particle_radius


def _is_live_tree(tree):
    return tree is not None and LIVE_KEY in tree and tree.get(PREVIEW_OWNER_KEY) and graph.is_editable(tree)


def remove_live_tree(tree):
    # A duplicate can still reference the original pool's temporary modifier.
    if tree.users:
        for source in bpy.data.objects:
            if not graph.is_editable(source):
                continue
            for modifier in list(source.modifiers):
                if isinstance(modifier, bpy.types.NodesModifier) and modifier.node_group == tree:
                    source.modifiers.remove(modifier)
    sprites.remove_tree(tree)


def remove_orphaned_displays() -> None:
    # Undo and autosaves can resurrect a display without its in-memory solver.
    for tree in list(bpy.data.node_groups):
        if _is_live_tree(tree):
            remove_live_tree(tree)
