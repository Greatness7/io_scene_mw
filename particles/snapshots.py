"""Read authored inputs for saved-particle watches and failed preview retries."""

from __future__ import annotations

import hashlib
import json
from typing import Any, NamedTuple

import bpy

from . import attributes, emitters, graph


def _animated_fields(owner: Any) -> set[tuple[int, str]]:
    # Nested node properties can't build their own RNA paths. Resolve the curves from their owner.
    fields = set()
    for path in emitters.animated_paths(owner):
        parent, _, name = path.rpartition(".")
        if not parent:
            continue
        try:
            group = owner.path_resolve(parent)
        except ValueError:  # A deleted node may leave a curve behind.
            continue
        if isinstance(group, bpy.types.PropertyGroup):
            fields.add((group.as_pointer(), name))
    return fields


def _property_values(prop: Any, ignored: set[tuple[int, str]]) -> dict[str, Any]:
    values = {}
    pointer = prop.as_pointer()
    for field in prop.bl_rna.properties:
        name = field.identifier

        # Derived UI fields would count the same inputs twice.
        if name.startswith("flag_") or name == "preview_birth_rate":
            continue
        if name == "rna_type" or name.endswith("_problem") or (pointer, name) in ignored:
            continue

        value = getattr(prop, name)
        if field.type == "COLLECTION":
            value = [_property_values(item, ignored) for item in value]
        elif field.type == "POINTER":
            value = value.name_full if isinstance(value, bpy.types.ID) else None
        elif getattr(field, "is_array", False):
            value = list(value)
        values[name] = value
    return values


class ParticleSettings(NamedTuple):
    values: dict[str, Any]
    graph_error: str | None = None


# Simulation uses the vertex count, ignores exported bounds and sees the effective frame range.
_IGNORED = frozenset({"num_particles", "static_bound", "use_scene_range"})


def particle_settings(prop: Any, *, scene: Any, exclude_animated=False, exclude=frozenset()) -> ParticleSettings:
    """Read active settings without sampling transforms or mesh data."""
    ignored = _animated_fields(prop.id_data) if exclude_animated else set()
    properties = _property_values(prop, ignored)
    for key in _IGNORED | exclude:
        properties.pop(key, None)

    # Keep animated fields excluded during playback and ignore edits to disconnected timing.
    if prop.controller_present:
        timing = graph.timing(prop, scene if scene is not None else bpy.context.scene)
        for key, value in timing._asdict().items():
            if key in properties:
                properties[key] = value

    # Moving, renaming or editing a detached node has no bearing on the simulation.
    try:
        effects = prop.effects
    except ValueError as error:
        return ParticleSettings(properties, str(error))

    # Effect animation belongs to the node tree. The pool's curves live on the object.
    ignored_effects = _animated_fields(prop.id_data.mw.particle_tree) if exclude_animated else set()
    properties["modifiers"] = [_property_values(item, ignored_effects) for item in effects.modifiers]
    properties["colliders"] = [_property_values(item, ignored_effects) for item in effects.colliders]
    return ParticleSettings(properties)


def input_fingerprint(bl_object: Any, *, scene: Any = None) -> str:
    """Read authored inputs so a failed preview can retry when the user repairs them."""
    prop = bl_object.mw.particles
    if scene is None:
        scene = bpy.context.scene

    values = {
        "properties": particle_settings(prop, scene=scene),
        "fps": scene.render.fps,
        "range": [scene.frame_start, scene.frame_end],
        # Sprites use the active slot, which can be linked to the object instead of the mesh.
        "material": bl_object.active_material.name_full if bl_object.active_material else None,
        "particle_transform": emitters.transform_signature(bl_object),
    }

    if prop.emitter is not None:
        values["emitter_transform"] = emitters.transform_signature(prop.emitter, prop.emitter_bone)
        values["culled"] = prop.emitter.mw.flag_app_culled
    if prop.controller_type == "NiBSPArrayController":
        try:
            values["array_emitters"] = emitters.input_values(prop, scene=scene)
        except ValueError as error:
            values["array_emitters"] = str(error)

    mesh = bl_object.data
    positions, fields = attributes.read_pool(mesh)
    digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode())
    digest.update(positions.tobytes())

    # Even unsupported mw_* attributes contribute their name and storage type.
    for field in sorted(mesh.attributes, key=lambda attr: attr.name):
        name = field.name
        if name in attributes.SOURCE_TYPES or (name.startswith("mw_") and not name.startswith(attributes.PREVIEW_PREFIX)):
            digest.update(f"{name}:{field.domain}:{field.data_type}".encode())
            if name in fields:
                digest.update(fields[name].tobytes())
    return digest.hexdigest()
