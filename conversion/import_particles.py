"""Import NIF particle geometry, its controller and the controller's effect chains as Blender source data."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from es3 import nif

from ..particles import attributes, graph


PARTICLE_DATA_TYPES = {
    nif.NiParticles: nif.NiParticlesData,
    nif.NiAutoNormalParticles: nif.NiAutoNormalParticlesData,
    nif.NiRotatingParticles: nif.NiRotatingParticlesData,
}
_MODIFIER_TYPES = {
    nif.NiParticleGrowFade,
    nif.NiGravity,
    nif.NiParticleColorModifier,
    nif.NiParticleBomb,
}
_COLLIDER_TYPES = {nif.NiPlanarCollider, nif.NiSphericalCollider}


def is_particle_geometry(source: Any) -> bool:
    return type(source) in PARTICLE_DATA_TYPES


def particle_controller(geometry: Any) -> Any:
    """Return the controller that import keeps, the first particle controller in the chain, or None."""
    chain, _cyclic = _walk_chain(geometry.controller)
    return next((item for item in chain if isinstance(item, nif.NiParticleSystemController)), None)


def set_scene_range(scene: Any, data: nif.NiStream, pools: list[Any]) -> None:
    """An empty scene can adopt a particle cycle if the retained controllers agree."""
    # Use the repaired range of each imported pool. Discarded controllers don't set the timeline.
    ranges = {graph.whole_frame_range(prop) for prop in pools if prop.controller_present}
    if not ranges:
        return
    ranges.update(
        graph.whole_frame_range(item)
        for item in data.objects_of_type(nif.NiTimeController)
        if not isinstance(item, nif.NiParticleSystemController)
    )
    if len(ranges) != 1 or (frames := ranges.pop()) is None:
        return
    start, stop = frames
    fields = scene.bl_rna.properties
    if fields["frame_start"].hard_min <= start <= stop <= fields["frame_end"].hard_max:
        scene.frame_start, scene.frame_end = start, stop


def import_particle_source(target_object: Any, geometry: Any, fps: float, warn: Callable[[str], None]) -> None:
    """Copy the particle geometry, its controller and the effect chains onto a new mesh object.

    Report repairs separately from unresolved losses, which block preview and export.
    """
    prop = target_object.mw.particles
    prop.enabled = True
    prop.geometry_type = type(geometry).__name__
    problems: list[str] = []
    repairs: list[str] = []

    chain, cyclic = _walk_chain(geometry.controller)
    if cyclic:
        problems.append("controller chain is cyclic")
    controllers = [item for item in chain if isinstance(item, nif.NiParticleSystemController)]

    # The particle tree's fixed nodes depend on whether the pool has a controller.
    controller = controllers[0] if controllers else None
    prop.controller_present = controller is not None
    tree = graph.create_tree(target_object)
    if controller is not None:
        if len(controllers) > 1:
            # Morrowind runs all active controllers on the same particles (runtime reference §3.7).
            repairs.append(f"kept only the first of {len(controllers)} particle controllers, playback may differ")
        prop.controller_type = type(controller).__name__
        _populate_controller_properties(prop, controller, fps, repairs)
        _populate_modifiers(tree, controller, fps, target_object.name, problems, repairs)
        _populate_colliders(tree, controller, target_object.name, problems, repairs)

    data_type = PARTICLE_DATA_TYPES[type(geometry)]
    data = geometry.data
    if type(data) is not data_type:
        actual = "None" if data is None else type(data).__name__
        problems.append(f"{type(geometry).__name__} requires {data_type.__name__}, got {actual}")
        # An empty pool still gets every source attribute.
        data = data_type()
    _populate_pool(target_object.data, prop, data, controller, problems, repairs)

    if repairs:
        warn(f"Particle system '{target_object.name}': {', '.join(repairs)}")
    prop.import_problem = "\n".join(problems)
    if prop.import_problem:
        warn(f"Particle system '{target_object.name}': {', '.join(problems)}")


def _walk_chain(head: Any) -> tuple[list[Any], bool]:
    """Follow the `next` links from `head`. Returns the items, and whether the chain loops back on itself."""
    items = []
    seen = set()
    current = head
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        items.append(current)
        current = current.next
    return items, current is not None


def _set_bounded(prop: Any, field: str, value: float, label: str, repairs: list[str]) -> None:
    # Compare against the source before RNA clamps the value or an update callback repairs it.
    bounds = prop.bl_rna.properties[field]
    if not np.isfinite(value):
        value = bounds.default
        repairs.append(f"replaced nonfinite {label} with {value:g}")
    elif value < bounds.hard_min:
        repairs.append(f"clamped {label} to {bounds.hard_min:g}")
    setattr(prop, field, float(value))


def _populate_controller_properties(prop: Any, controller: Any, fps: float, repairs: list[str]) -> None:
    prop.controller_flags = int(controller.flags)
    prop.frequency = float(controller.frequency)
    prop.phase = float(controller.phase)
    prop.start_time = float(controller.start_time)
    stop = float(controller.stop_time)
    if stop < controller.start_time:
        stop = prop.start_time
        repairs.append(f"clamped controller stop to start frame {stop:g}")
    prop.stop_time = stop
    prop.speed = float(controller.speed)
    prop.speed_variation = float(controller.speed_variation)
    prop.declination_angle = float(controller.declination_angle)
    prop.declination_variation = float(controller.declination_variation)
    prop.planar_angle = float(controller.planar_angle)
    prop.planar_angle_variation = float(controller.planar_angle_variation)
    prop.initial_normal = tuple(map(float, controller.initial_normal))
    prop.initial_color = tuple(map(float, controller.initial_color))
    prop.initial_size = float(controller.initial_size)
    prop.emit_start_time = float(controller.emit_start_time)
    prop.emit_stop_time = float(controller.emit_stop_time)
    prop.reset_particle_system = bool(controller.reset_particle_system)
    _set_bounded(prop, "birth_rate", controller.birth_rate, "birth rate", repairs)
    _import_lifespan(prop, controller, fps, repairs)
    prop.use_birth_rate = bool(controller.use_birth_rate)
    prop.spawn_on_death = bool(controller.spawn_on_death)
    prop.emitter_width = float(controller.emitter_width)
    prop.emitter_height = float(controller.emitter_height)
    prop.emitter_depth = float(controller.emitter_depth)
    prop.spawn_generations = int(controller.spawn_generations)
    prop.spawn_percentage = float(controller.spawn_percentage)
    prop.spawn_multiplier = int(controller.spawn_multiplier)
    prop.spawned_speed_chaos = float(controller.spawned_speed_chaos)
    prop.spawned_direction_chaos = float(controller.spawned_direction_chaos)
    prop.static_bound = bool(controller.static_bound)


def _import_lifespan(prop: Any, controller: Any, fps: float, repairs: list[str]) -> None:
    if not np.isfinite(controller.lifespan) or controller.lifespan <= 0:
        prop.lifespan = fps
        repairs.append("replaced invalid lifespan with 1 second")
    else:
        _set_bounded(prop, "lifespan", controller.lifespan, "lifespan", repairs)
    if not np.isfinite(controller.lifespan_variation):
        prop.lifespan_variation = 0
        repairs.append("removed nonfinite lifespan variation")
    else:
        spread = np.float32(controller.lifespan_variation)
        prop.lifespan_variation = float(spread)
        if prop.lifespan_variation != spread:
            repairs.append("reduced lifespan variation to keep all lifetimes positive")


def _populate_modifiers(tree: Any, controller: Any, fps: float, name: str, problems: list[str], repairs: list[str]) -> None:
    modifiers, cyclic = _walk_chain(controller.particle_modifier)
    if cyclic:
        problems.append("particle modifier chain is cyclic")
    for number, modifier in enumerate(modifiers, 1):
        if isinstance(modifier, nif.NiParticleRotation):
            # Morrowind never draws particle rotation, so the modifier changes nothing in game.
            print(f"Note: Particle system '{name}' dropped NiParticleRotation, which has no effect in Morrowind")
            continue
        if type(modifier) not in _MODIFIER_TYPES:
            print(f"Warning: Particle system '{name}' skipped unsupported modifier {type(modifier).__name__}")
            continue
        if isinstance(modifier, nif.NiParticleColorModifier):
            _import_color_modifier(tree, modifier.color_data, fps, number, repairs)
            continue
        settings = graph.append_effect(tree, "modifiers", type(modifier).__name__).modifier
        _copy_modifier(settings, modifier, number, repairs)


def _import_color_modifier(tree: Any, data: Any, fps: float, number: int, repairs: list[str]) -> None:
    # The stream's time scaling turned every NiColorData key time into frames. Particle color
    # keys are fractions of the lifespan instead, so undo that scaling before comparing times.
    rows = data.keys if isinstance(data, nif.NiColorData) else ()
    keys = {}
    for row in rows:
        if np.isfinite(row).all():
            # Keep the last colour at a repeated age.
            keys[float(np.float32(row[0] / fps))] = row[1:5]
    if not keys:
        repairs.append(f"dropped colour modifier {number} without usable keys")
        return

    settings = graph.append_effect(tree, "modifiers", "NiParticleColorModifier").modifier
    times = sorted(keys)
    repaired = len(keys) != len(rows) or list(keys) != times
    for time in times:
        rgba = keys[time]
        key = settings.color_keys.add()
        key.time = time
        if np.any((rgba < 0) | (rgba > 1)):
            rgba = np.clip(rgba, 0, 1)
            repaired = True
        key.color = tuple(map(float, rgba))
    if repaired:
        repairs.append(f"repaired colour modifier {number} key times or RGBA values")


def _copy_modifier(settings: Any, modifier: Any, number: int, repairs: list[str]) -> None:
    if isinstance(modifier, nif.NiParticleGrowFade):
        settings.grow_time = float(modifier.grow_time)
        settings.fade_time = float(modifier.fade_time)
    elif isinstance(modifier, nif.NiGravity):
        settings.gravity_decay = float(modifier.decay)
        settings.strength = float(modifier.strength)
        settings.force_type = nif.NiGravity.ForceType(modifier.force_type).name
        settings.position = tuple(map(float, modifier.position))
        settings.direction = tuple(map(float, modifier.direction))
    elif isinstance(modifier, nif.NiParticleBomb):
        _set_bounded(settings, "bomb_decay", modifier.decay, f"bomb modifier {number} cutoff", repairs)
        settings.duration = float(modifier.duration)
        settings.delta_v = float(modifier.delta_v)
        settings.start_time = float(modifier.start_time)
        settings.decay_type = nif.NiParticleBomb.DecayType(modifier.decay_type).name
        settings.symmetry_type = nif.NiParticleBomb.SymmetryType(modifier.symmetry_type).name
        settings.position = tuple(map(float, modifier.position))
        settings.direction = tuple(map(float, modifier.direction))


def _populate_colliders(tree: Any, controller: Any, name: str, problems: list[str], repairs: list[str]) -> None:
    colliders, cyclic = _walk_chain(controller.particle_collider)
    if cyclic:
        problems.append("particle collider chain is cyclic")
    for number, collider in enumerate(colliders, 1):
        if type(collider) not in _COLLIDER_TYPES:
            print(f"Warning: Particle system '{name}' skipped unsupported collider {type(collider).__name__}")
            continue
        settings = graph.append_effect(tree, "colliders", type(collider).__name__).collider
        _set_bounded(settings, "bounce", collider.bounce, f"collider {number} bounce", repairs)
        settings.position = tuple(map(float, collider.position))
        if isinstance(collider, nif.NiPlanarCollider):
            _set_bounded(settings, "width", collider.width, f"collider {number} width", repairs)
            _set_bounded(settings, "height", collider.height, f"collider {number} height", repairs)
            settings.x_axis = tuple(map(float, collider.x_axis))
            settings.y_axis = tuple(map(float, collider.y_axis))
            settings.normal = tuple(map(float, collider.normal))
            settings.distance = float(collider.distance)
        elif isinstance(collider, nif.NiSphericalCollider):
            _set_bounded(settings, "radius", collider.radius, f"collider {number} radius", repairs)


def _populate_pool(mesh: Any, prop: Any, data: Any, controller: Any, problems: list[str], repairs: list[str]) -> None:
    """Make one mesh vertex for each pool slot, and copy the slots' state into point attributes."""
    count = len(data.vertices)
    mesh.from_pydata(data.vertices, (), ())

    prop.num_particles = int(data.num_particles)
    prop.data_num_active = int(data.num_active)
    prop.particle_radius = float(data.particle_radius)
    prop.has_sizes = bool(data.has_sizes)

    # LinkObject (0x70B640) replaces the entire record array on a count mismatch.
    # Keeping even the first few records alive would change how the effect starts.
    records = []
    if controller is not None:
        prop.particle_record_count = count
        if len(controller.particles) != count:
            repairs.append(
                f"reset saved particles because {len(controller.particles)} records did not match {count} vertices"
            )
            prop.num_active = prop.data_num_active = 0
        else:
            records = controller.particles
            prop.num_active = int(controller.num_active_particles)

    active_count = attributes.active_count(prop)
    if active_count > count:
        problems.append(f"active count {active_count} is outside pool capacity {count}")
    active = attributes.active_mask(prop, count)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_ACTIVE, "BOOLEAN", active)

    _add_record_attributes(mesh, records, count)

    # Without serialized sizes, every particle has the full radius.
    sizes = data.sizes if data.has_sizes else np.ones(count, dtype=np.float32)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_SIZE, "FLOAT", sizes)

    _add_optional_attribute(mesh, attributes.ATTRIBUTE_COLOR, "FLOAT_COLOR", data.vertex_colors, problems)
    _add_optional_attribute(mesh, attributes.ATTRIBUTE_NORMAL, "FLOAT_VECTOR", data.normals, problems)


def _add_record_attributes(mesh: Any, records: list[Any], count: int) -> None:
    """Copy the controller's records into point attributes. Empty and static pools start with zeros."""
    velocity = np.zeros((count, 3), dtype=np.float32)
    age = np.zeros(count, dtype=np.float32)
    lifespan = np.zeros(count, dtype=np.float32)
    last_update = np.zeros(count, dtype=np.float32)
    generation = np.zeros(count, dtype=np.int32)
    vertex_index = np.zeros(count, dtype=np.int32)
    for index, particle in enumerate(records):
        velocity[index] = particle.velocity
        age[index] = particle.age
        lifespan[index] = particle.lifespan
        last_update[index] = particle.last_update
        generation[index] = particle.generation
        vertex_index[index] = particle.index

    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_VELOCITY, "FLOAT_VECTOR", velocity)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_AGE, "FLOAT", age)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_LIFESPAN, "FLOAT", lifespan)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_LAST_UPDATE, "FLOAT", last_update)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_GENERATION, "INT", generation)
    attributes.add_point_attribute(mesh, attributes.ATTRIBUTE_VERTEX_INDEX, "INT", vertex_index)


def _add_optional_attribute(mesh: Any, name: str, data_type: str, values: Any, problems: list[str]) -> None:
    """Copy one of the geometry's optional arrays, if the file has it."""
    if len(values) == 0:
        return

    # The file sizes these arrays by its vertex count, even when it leaves out the vertices.
    count = len(mesh.vertices)
    if len(values) != count:
        problems.append(f"pool has {count} vertices but {len(values)} {name} rows")
        return
    attributes.add_point_attribute(mesh, name, data_type, values)
