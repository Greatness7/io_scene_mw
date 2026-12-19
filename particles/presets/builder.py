"""Build editable particle effects directly in the active collection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bpy

from . import Preset
from .layer import Layer
from .. import attributes, graph, preview, runtime
from ... import nif_shader
from ...conversion.import_materials import resolve_texture_path
from ...preferences import Preferences


def new_empty(name: str, collection, parent, size: float):
    ob: Any = bpy.data.objects.new(name, None)
    ob.empty_display_size = size
    collection.objects.link(ob)
    ob.parent = parent
    return ob


def _load_textures(layers: tuple[Layer, ...], preferences) -> dict[str, bpy.types.Image]:
    # Resolve the whole effect before creating any objects. Several layers can use the same image.
    directories = tuple(Path(bpy.path.abspath(item.name)) for item in preferences.texture_paths)
    paths = {}
    for layer in layers:
        if layer.texture in paths:
            continue
        path = resolve_texture_path(layer.texture, directories)
        if not path.is_file():
            raise FileNotFoundError(
                f"Cannot find {layer.texture}. Add the extracted Textures folder to Morrowind Texture Paths"
            )
        paths[layer.texture] = path
    return {name: bpy.data.images.load(str(path), check_existing=True) for name, path in paths.items()}


def _pool(name: str, collection, root, emitter, count: int):
    # Name the object directly, because the mesh gains a suffix when an unused mesh already has the name.
    mesh = bpy.data.meshes.new(name)
    ob: Any = bpy.data.objects.new(name, mesh)
    collection.objects.link(ob)
    ob.parent = root

    prop = ob.mw.particles
    prop.enabled = True
    prop.geometry_type = "NiAutoNormalParticles"
    prop.has_sizes = True
    prop.num_particles = prop.particle_record_count = count
    prop.controller_type = "NiParticleSystemController"
    prop.controller_flags = graph.ACTIVE_FLAG
    prop.use_scene_range = True
    prop.planar_angle_variation = math.pi  # a full azimuth gives a cone around the emitter's +Z
    prop.emitter = emitter
    graph.create_tree(ob)

    # Slots start inactive. The controller supplies each particle's colour at birth.
    mesh.vertices.add(count)
    attributes.add_source_attributes(mesh, prop, count)
    mesh.uv_layers.new(name="UVMap")  # import gives every pool this empty layer
    mesh.update()
    return ob


def _material(ob):
    material: Any = nif_shader.create_material(ob.name)
    ob.data.materials.append(material)
    prop = material.mw
    nif_shader.set_particle_depth_defaults(prop)
    prop.base_texture.layer = ob.data.uv_layers.active.name
    prop.bind_particle_colors()
    return prop


def _modifiers(tree, layer: Layer, scale: float, fps: float) -> None:
    strength = math.hypot(*layer.gravity)
    if strength:
        gravity = graph.append_effect(tree, "modifiers", "NiGravity").modifier
        gravity.force_type = "FORCE_PLANAR"
        gravity.strength = strength * scale
        gravity.direction = tuple(v / strength for v in layer.gravity)

    if layer.pull:
        gravity = graph.append_effect(tree, "modifiers", "NiGravity").modifier
        gravity.force_type = "FORCE_SPHERICAL"
        gravity.strength = layer.pull * scale
        gravity.position = tuple(v * scale for v in layer.position)

    if layer.grow or layer.fade:
        size = graph.append_effect(tree, "modifiers", "NiParticleGrowFade").modifier
        size.grow_time = layer.grow * fps
        size.fade_time = layer.fade * fps

    if layer.keys:
        tint = graph.append_effect(tree, "modifiers", "NiParticleColorModifier").modifier
        for time, color in layer.keys:
            key = tint.color_keys.add()
            key.time = time
            key.color = color


def _build_layer(layer: Layer, image: bpy.types.Image, collection, root, scene, scale: float):
    name = f"{root.name} · {layer.name}"

    # The emitter comes first, so the engine has placed it before the controller reads it.
    emitter = new_empty(f"{name} Emitter", collection, root, 6 * scale)
    emitter.location = tuple(v * scale for v in layer.position)
    emitter.rotation_euler.y = math.radians(layer.tilt)
    ob = _pool(name, collection, root, emitter, layer.capacity)

    fps = scene.render.fps
    prop = ob.mw.particles
    prop.speed = layer.speed * scale
    prop.speed_variation = layer.speed_variation * scale
    prop.declination_variation = math.radians(layer.cone)
    prop.emitter_width, prop.emitter_height, prop.emitter_depth = (v * scale for v in layer.box)
    prop.birth_rate = layer.birth_rate
    prop.lifespan = layer.lifespan * fps
    prop.lifespan_variation = layer.lifespan_variation * fps

    # Start one lifetime early so the effect is already in flight on its first frame.
    prop.emit_start_time = scene.frame_start - layer.max_lifespan * fps
    prop.emit_stop_time = scene.frame_end
    prop.initial_color = layer.keys[0][1] if layer.keys else layer.color

    # An active controller replaces the geometry's radius with Initial Size when Morrowind loads the file.
    prop.particle_radius = prop.initial_size = layer.radius * scale
    _modifiers(ob.mw.particle_tree, layer, scale, fps)

    material = _material(ob)
    material.alpha_flags = 0x000D if layer.additive else 0x00ED
    material.alpha_threshold = 0
    material.sync_alpha_state()
    material.emissive_color[:3] = layer.emission
    material.base_texture.image = image
    material.base_texture.use_repeat = False
    return ob


def _default_pool(collection, root, fps: float, scale: float, capacity: int, create_material: bool):
    emitter = new_empty("Effect Emitter", collection, root, 10 * scale)
    ob = _pool("Effect Particles", collection, root, emitter, capacity)
    prop = ob.mw.particles
    prop.speed = 100 * scale
    prop.declination_variation = 0.35
    prop.particle_radius = prop.initial_size = 10 * scale
    prop.lifespan = fps
    prop.birth_rate = 10
    prop.emit_stop_time = 10 * fps
    if create_material:
        _material(ob).use_alpha_blend = True
    return ob


def create(context, preset: Preset, *, capacity: int, create_material: bool) -> None:
    preferences = Preferences.from_context(context)
    scale = preferences.scale_correction
    images = _load_textures(preset.layers, preferences)
    collection = context.view_layer.active_layer_collection.collection
    scene = context.scene

    name, size = (preset.label, 15) if preset.layers else ("Effect", 20)
    root = new_empty(name, collection, None, size * scale)
    root.location = scene.cursor.location

    # NiBSParticleNode defaults to Animated, without which the engine never updates the controller.
    root.mw.node_type = "NiBSParticleNode"

    if preset.layers:
        pools = [_build_layer(layer, images[layer.texture], collection, root, scene, scale) for layer in preset.layers]
        active = root
    else:
        active = _default_pool(collection, root, scene.render.fps, scale, capacity, create_material)
        pools = [active]

    for selected in context.selected_objects:
        selected.select_set(False)
    active.select_set(True)
    context.view_layer.objects.active = active

    if preview.SUPPORTED:
        context.view_layer.update()  # the preview reads the emitters' world transforms
        for ob in pools:
            runtime.refresh(ob, restart=True)
