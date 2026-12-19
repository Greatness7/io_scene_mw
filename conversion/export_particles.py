"""Build NIF particle blocks from the source data that import keeps or authoring creates."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from es3 import nif

from ..particles import attributes, collisions, graph, modifiers
from . import export_materials
from .particle_records import clean_inactive_records
from .runtime import ExportRuntime


# Morrowind never reads the quaternions of NiRotatingParticles and draws it like NiAutoNormalParticles,
# so export writes the latter and drops the rotations.
GEOMETRY_TYPES = {
    "NiParticles": (nif.NiParticles, nif.NiParticlesData),
    "NiAutoNormalParticles": (nif.NiAutoNormalParticles, nif.NiAutoNormalParticlesData),
    "NiRotatingParticles": (nif.NiAutoNormalParticles, nif.NiAutoNormalParticlesData),
}
# The array controller has the same file layout. Its flags choose node or vertex emission.
CONTROLLER_TYPES = {
    "NiParticleSystemController": nif.NiParticleSystemController,
    "NiBSPArrayController": nif.NiBSPArrayController,
}


def validate_object(source: Any, scene: Any, *, extract_keyframe_data: bool) -> list[str]:
    """Return every reason the particle object can't be exported, each as a sentence that names the object."""
    prop = source.mw.particles
    problems = []
    if prop.import_problem:
        problems.append(f"has unresolved imported data loss: {', '.join(prop.import_problem.splitlines())}")
    if prop.geometry_type not in GEOMETRY_TYPES:
        problems.append(f"uses unsupported particle geometry type {prop.geometry_type or '(unknown)'}")
    if extract_keyframe_data:
        problems.append("cannot be exported with Extract Keyframe Data")

    try:
        effects = prop.effects
    except ValueError as error:
        problems.append(f"has an invalid particle graph: {error}")
        effects = None

    if not prop.controller_present:
        problems.extend(_static_problems(source))
    elif effects is not None:
        problems.extend(_controller_problems(prop, effects, scene))

    problems.extend(_pool_problems(source))
    if sum(slot.material is not None for slot in source.material_slots) > 1:
        problems.append("uses more than one material")
    return [f"particle object '{source.name}' {problem}" for problem in problems]


def _static_problems(source: Any) -> list[str]:
    # A static pool has nowhere to write these, so refuse rather than drop them.
    prop = source.mw.particles
    tree = source.mw.particle_tree
    features = (
        (prop.emitter is not None or prop.emitter_bone, "an emitter"),
        (tree and graph.nodes_of(tree, "modifiers"), "particle modifiers"),
        (tree and graph.nodes_of(tree, "colliders"), "particle colliders"),
    )
    return [f"has {feature} but no particle controller" for present, feature in features if present]


def _controller_problems(prop: Any, effects: graph.Effects, scene: Any) -> list[str]:
    problems = []
    if prop.controller_type not in CONTROLLER_TYPES:
        problems.append(f"uses unsupported controller type {prop.controller_type or '(unknown)'}")
    if prop.emitter is None:
        problems.append("has no emitter. Include or assign its emitter object")
    elif prop.emitter_bone and prop.emitter.type != "ARMATURE":
        problems.append(
            f"names emitter bone '{prop.emitter_bone}', but its emitter '{prop.emitter.name}' is not an armature"
        )
    elif prop.emitter_bone and prop.emitter_bone not in prop.emitter.pose.bones:
        problems.append(f"names emitter bone '{prop.emitter_bone}', which armature '{prop.emitter.name}' does not have")
    if prop.lifespan <= abs(prop.lifespan_variation) / 2:
        problems.append("requires Lifespan greater than half the absolute Variation")
    elif not prop.use_birth_rate and prop.birth_duration(scene) <= 0:
        problems.append("requires a positive emission interval for automatic birth rate")
    if prop.use_birth_rate and (not np.isfinite(prop.birth_rate) or prop.birth_rate < 0):
        problems.append("requires a finite, nonnegative Birth Rate")
    try:
        modifiers.validate(effects)
    except ValueError as error:
        problems.append(f"has an invalid particle modifier: {error}")
    try:
        # The preview runs the same check. The engine divides by the sphere radius and never guards
        # degenerate planes.
        collisions.validate(effects)
    except ValueError as error:
        problems.append(f"has an invalid particle collider: {error}")
    return problems


def _pool_problems(source: Any) -> list[str]:
    """Check the serialized counts and the source attributes against the pool capacity, the vertex count."""
    prop = source.mw.particles
    mesh = source.data
    count = len(mesh.vertices)
    problems = []
    for problem in attributes.source_problems(mesh):
        problems.append(f"has an unusable source attribute: {problem}")
    if count > 65535:
        problems.append(f"has {count} vertices, exceeding the NIF limit of 65535")
    if prop.controller_present:
        if prop.particle_record_count != count:
            problems.append(f"particle record count {prop.particle_record_count} differs from pool capacity {count}")
        if prop.num_active > count:
            problems.append(f"controller active count {prop.num_active} is outside pool capacity {count}")
    if prop.data_num_active > count:
        problems.append(f"geometry active count {prop.data_num_active} is outside pool capacity {count}")

    for name in attributes.required_attributes(prop):
        if name not in mesh.attributes:
            problems.append(f"is missing source attribute {name}")

    if prop.controller_present:
        # The file stores both integers for every slot. Only active indices address vertices.
        for name in (attributes.ATTRIBUTE_GENERATION, attributes.ATTRIBUTE_VERTEX_INDEX):
            if name not in mesh.attributes or attributes.source_problem(mesh, name):
                continue
            values = attributes.read_source_attribute(mesh, name)
            if not attributes.fits_ushort(values):
                problems.append(f"requires {name} values between 0 and 65535")
            if name == attributes.ATTRIBUTE_VERTEX_INDEX:
                indices = values[: prop.num_active]
                if np.any((indices < 0) | (indices >= count)):
                    problems.append(f"has an active particle referencing a vertex outside pool capacity {count}")

    if attributes.ATTRIBUTE_ACTIVE in mesh.attributes and not attributes.source_problem(mesh, attributes.ATTRIBUTE_ACTIVE):
        owner = "controller" if prop.controller_present else "geometry"
        active = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_ACTIVE)
        if not np.array_equal(active, attributes.active_mask(prop, count)):
            problems.append(f"mw_active is not the dense prefix described by the {owner} active count")
    return problems


def create_particle(source: Any, runtime: ExportRuntime, material_context: Any) -> Any:
    """Build the particle geometry block of a validated object, with its data, controller and material."""
    prop = source.mw.particles
    geometry_class, data_class = GEOMETRY_TYPES[prop.geometry_type]
    mesh = source.data

    vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices.ravel())
    data = data_class(
        vertices=vertices,
        num_particles=prop.num_particles,
        num_active=prop.data_num_active,
        particle_radius=prop.particle_radius,
        has_sizes=prop.has_sizes,
    )
    if prop.has_sizes:
        data.sizes = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_SIZE)
    if attributes.ATTRIBUTE_NORMAL in mesh.attributes:
        data.normals = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_NORMAL)
    if attributes.ATTRIBUTE_COLOR in mesh.attributes:
        data.vertex_colors = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_COLOR)

    output = geometry_class(data=data)
    if prop.controller_present:
        controller = _create_controller(prop, mesh, runtime)
        controller.target = output
        output.controller = controller
    export_materials.export_material(source.active_material, output, source, material_context, is_collider=False)
    data.update_center_radius(exact=True)
    return output


def _create_controller(prop: Any, mesh: Any, runtime: ExportRuntime) -> Any:
    timing = graph.timing(prop, runtime)
    emit_stop_time = prop.emit_stop_time
    if prop.use_birth_rate and prop.birth_rate == 0:
        # A closed window skips Morrowind's division by the rate but keeps the gated first birth.
        emit_stop_time = min(emit_stop_time, prop.emit_start_time)
    controller = CONTROLLER_TYPES[prop.controller_type](
        flags=timing.controller_flags,
        frequency=timing.frequency,
        phase=timing.phase,
        start_time=timing.start_time,
        stop_time=timing.stop_time,
        speed=prop.speed,
        speed_variation=prop.speed_variation,
        declination_angle=prop.declination_angle,
        declination_variation=prop.declination_variation,
        planar_angle=prop.planar_angle,
        planar_angle_variation=prop.planar_angle_variation,
        initial_normal=np.array(prop.initial_normal, dtype=np.float32),
        initial_color=np.array(prop.initial_color, dtype=np.float32),
        initial_size=prop.initial_size,
        emit_start_time=prop.emit_start_time,
        emit_stop_time=emit_stop_time,
        reset_particle_system=int(timing.reset_particle_system),
        birth_rate=prop.birth_rate,
        lifespan=prop.lifespan,
        lifespan_variation=prop.lifespan_variation,
        use_birth_rate=int(prop.use_birth_rate),
        spawn_on_death=int(prop.spawn_on_death),
        emitter_width=prop.emitter_width,
        emitter_height=prop.emitter_height,
        emitter_depth=prop.emitter_depth,
        spawn_generations=prop.spawn_generations,
        spawn_percentage=prop.spawn_percentage,
        spawn_multiplier=prop.spawn_multiplier,
        spawned_speed_chaos=prop.spawned_speed_chaos,
        spawned_direction_chaos=prop.spawned_direction_chaos,
        num_active_particles=prop.num_active,
        static_bound=int(timing.static_bound),
    )
    controller.particles = _create_records(mesh)
    clean_inactive_records(controller, 1 / runtime.fps, runtime.scale_correction)

    effects = prop.effects
    modifiers = []
    for settings in effects.modifiers:
        # Older blend files could contain empty colour modifiers. Skip them as the preview does.
        if settings.modifier_type == "NiParticleColorModifier" and not settings.color_keys:
            continue
        # Preview disables these bombs. Morrowind can divide by zero at the origin.
        if settings.modifier_type == "NiParticleBomb" and settings.decay_type != "NONE" and settings.bomb_decay <= 0:
            continue
        modifiers.append(_create_modifier(settings, runtime.fps))
    colliders = [_create_collider(settings) for settings in effects.colliders]
    controller.particle_modifier = _link_chain(modifiers, controller)
    controller.particle_collider = _link_chain(colliders, controller)
    return controller


def _create_records(mesh: Any) -> list[Any]:
    """Build the controller's per-particle record of each pool slot from the source attributes."""
    velocity = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_VELOCITY)
    age = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_AGE)
    lifespan = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_LIFESPAN)
    last_update = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_LAST_UPDATE)
    generation = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_GENERATION)
    vertex_index = attributes.read_source_attribute(mesh, attributes.ATTRIBUTE_VERTEX_INDEX)
    return [
        nif.NiPerParticleData(
            velocity=velocity[index].copy(),
            age=float(age[index]),
            lifespan=float(lifespan[index]),
            last_update=float(last_update[index]),
            generation=int(generation[index]),
            index=int(vertex_index[index]),
        )
        for index in range(len(mesh.vertices))
    ]


def _create_modifier(settings: Any, fps: float) -> Any:
    kind = settings.modifier_type
    if kind == "NiGravity":
        return nif.NiGravity(
            decay=settings.gravity_decay,
            strength=settings.strength,
            force_type=nif.NiGravity.ForceType[settings.force_type],
            position=np.array(settings.position, dtype=np.float32),
            direction=np.array(settings.direction, dtype=np.float32),
        )
    if kind == "NiParticleGrowFade":
        return nif.NiParticleGrowFade(grow_time=settings.grow_time, fade_time=settings.fade_time)
    if kind == "NiParticleColorModifier":
        # The stream's time scaling will turn every NiColorData key time from frames into seconds.
        # Particle color keys are fractions of the lifespan instead, so cancel that scaling.
        keys = [(key.time * fps, *key.color) for key in settings.color_keys]
        color_data = nif.NiColorData(key_type=nif.NiColorData.KeyType.LIN_KEY, keys=np.asarray(keys, dtype=np.float32))
        return nif.NiParticleColorModifier(color_data=color_data)
    if kind == "NiParticleBomb":
        return nif.NiParticleBomb(
            decay=settings.bomb_decay,
            duration=settings.duration,
            delta_v=settings.delta_v,
            start_time=settings.start_time,
            decay_type=nif.NiParticleBomb.DecayType[settings.decay_type],
            symmetry_type=nif.NiParticleBomb.SymmetryType[settings.symmetry_type],
            position=np.array(settings.position, dtype=np.float32),
            direction=np.array(settings.direction, dtype=np.float32),
        )
    raise ValueError(f"Unsupported particle modifier: {kind}")


def _create_collider(settings: Any) -> Any:
    # Morrowind never reads the collide-spawn or die-on-collide flags, so the file has no field for them.
    kind = settings.collider_type
    if kind == "NiPlanarCollider":
        return nif.NiPlanarCollider(
            bounce=settings.bounce,
            height=settings.height,
            width=settings.width,
            position=np.array(settings.position, dtype=np.float32),
            x_axis=np.array(settings.x_axis, dtype=np.float32),
            y_axis=np.array(settings.y_axis, dtype=np.float32),
            normal=np.array(settings.normal, dtype=np.float32),
            distance=settings.distance,
        )
    if kind == "NiSphericalCollider":
        return nif.NiSphericalCollider(
            bounce=settings.bounce,
            radius=settings.radius,
            position=np.array(settings.position, dtype=np.float32),
        )
    raise ValueError(f"Unsupported particle collider: {kind}")


def _link_chain(effects: list[Any], controller: Any) -> Any:
    """Link the effects in order and give each its controller. Returns the first effect, or None."""
    for effect, following in itertools.pairwise(effects):
        effect.next = following
    for effect in effects:
        effect.controller = controller
    return effects[0] if effects else None
