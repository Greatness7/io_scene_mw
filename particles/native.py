"""Sample evaluated Blender inputs and advance one native particle controller."""

from __future__ import annotations

import platform
from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
from mathutils import Matrix

from . import attributes, collisions, emitters, graph, modifiers, preview, simulation


def _load_solver():
    if not preview.SUPPORTED:
        return None

    target = (platform.system(), platform.machine().lower())
    package = {
        ("Windows", "amd64"): "windows",
        ("Windows", "x86_64"): "windows",
        ("Linux", "x86_64"): "linux",
        ("Darwin", "x86_64"): "macos.x86_64",
        ("Darwin", "arm64"): "macos.arm64",
    }.get(target)
    if package is None:
        return None

    # Platforms without a native build still display the saved pool.
    try:
        return import_module(f".{package}.mw_particles", __package__)
    except ImportError:
        return None


mw_particles: Any = _load_solver()

# A Python reload can leave an older extension loaded until Blender restarts.
SUPPORTED = getattr(mw_particles, "API_VERSION", None) == 3


class Saved(NamedTuple):
    """PyO3 reads these attributes by name into Saved in mw_particles/src/lib.rs.

    Pool geometry in mesh order, followed by the active controller records.
    """

    position: np.ndarray
    normal: np.ndarray | None
    color: np.ndarray | None
    size: np.ndarray
    vertex_index: np.ndarray
    velocity: np.ndarray
    age: np.ndarray
    lifespan: np.ndarray
    generation: np.ndarray
    last_update: np.ndarray


def _saved_particles(source) -> Saved:
    prop = source.mw.particles
    if prop.emitter is None:
        raise ValueError(preview.missing_emitter_error(prop))
    if problems := attributes.source_problems(source.data):
        raise ValueError(problems[0])

    positions, fields = attributes.read_pool(source.data)
    simulation.validate_source(source, fields)

    # A saved particle can point anywhere in the mesh. Only the controller
    # records have an inactive tail we can omit when starting playback.
    count = prop.num_active
    return Saved(
        positions,
        fields.get(attributes.ATTRIBUTE_NORMAL),
        fields.get(attributes.ATTRIBUTE_COLOR),
        fields[attributes.ATTRIBUTE_SIZE],
        fields[attributes.ATTRIBUTE_VERTEX_INDEX][:count],
        fields[attributes.ATTRIBUTE_VELOCITY][:count],
        fields[attributes.ATTRIBUTE_AGE][:count],
        fields[attributes.ATTRIBUTE_LIFESPAN][:count],
        fields[attributes.ATTRIBUTE_GENERATION][:count],
        fields[attributes.ATTRIBUTE_LAST_UPDATE][:count],
    )


class Sample(NamedTuple):
    """PyO3 reads Sample, Settings and TimingSettings by name. Only Python uses pool_world."""

    fps: int
    timing: graph.Timing
    settings: Any
    pool_world: np.ndarray
    emitter_to_pool: list[list[float]]
    birth_rate: float
    visible: bool
    segments: list[tuple[list[float], list[float]]]
    vertices: list[tuple[np.ndarray, list[list[float]]]]


def _controller(inputs: Sample, *, has_colors: bool):
    """Build the current tick in wire order. The extension owns all values after each call."""
    controller = mw_particles.Controller(inputs)
    effects = inputs.settings.effects

    for number, modifier in enumerate(effects.modifiers, 1):
        match modifier.modifier_type:
            case "NiGravity":
                match modifier.force_type:
                    case "FORCE_PLANAR":
                        direction = modifier.direction[:]
                    case "FORCE_SPHERICAL":
                        direction = None
                    case unknown:
                        raise ValueError(f"Unknown gravity type {unknown}")
                controller.add_gravity(modifier.position[:], modifier.strength, modifier.gravity_decay, direction)

            case "NiParticleGrowFade":
                controller.add_grow_fade(modifier.grow_time, modifier.fade_time)

            case "NiParticleColorModifier":
                keys = modifiers.color_keys(modifier, number)
                if has_colors and keys:
                    controller.add_color(keys)

            case "NiParticleBomb":
                controller.add_bomb(
                    modifier.position[:],
                    modifier.start_time,
                    modifier.duration,
                    modifier.delta_v,
                    decay=(modifier.decay_type, modifier.bomb_decay),
                    symmetry=(modifier.symmetry_type, modifier.direction[:]),
                )

            case unknown:
                raise ValueError(f"Unsupported particle modifier {unknown}")

    for collider in collisions.validate(effects):
        if isinstance(collider, collisions.Plane):
            controller.add_plane(*collider)
        else:
            controller.add_sphere(*collider)
    return controller


def _world(depsgraph, source, bone: str = "") -> np.ndarray:
    # Without Bone Info a disabled rig can return a stale pose without an error.
    if bone and not preview.SUPPORTS_BONE_INFO and depsgraph.mode == "VIEWPORT" and source.hide_viewport:
        raise ValueError(f"Enable '{source.name}' in the viewport to preview bone emitters")

    world = emitters.emitter_world_matrix(source.evaluated_get(depsgraph), bone)
    if not np.all(np.isfinite(world)):
        raise ValueError(f"'{source.name}' has a non-finite transform")
    return world


def parent_bone(anchor) -> str:
    if anchor.parent.type == "ARMATURE" and anchor.parent_type == "BONE":
        return anchor.parent_bone
    return ""


def array_entries(source, scene):
    prop = source.mw.particles
    if prop.controller_type == "NiBSPArrayController":
        return emitters.array_emitters(prop, scene=scene)
    return ()


def _array_sources(source, entries, depsgraph, emitter_world):
    inverse = np.linalg.inv(emitter_world)
    segments, vertices = [], []

    for entry in entries:
        relative = inverse @ _world(depsgraph, entry.bl_object, entry.bone)
        if entry.kind == "vertices":
            points = emitters.vertex_positions(source, entry.bl_object)
            vertices.append((points, relative[:3].tolist()))
        else:
            parent = inverse @ _world(depsgraph, entry.parent_object, entry.parent_bone)
            segments.append((parent[:3, 3].tolist(), relative[:3, 3].tolist()))
    return segments, vertices


class Solver:
    """One controller and its latched transforms. The source mesh stays read-only."""

    def __init__(self, scene, source):
        self.scene = scene
        self.source = source
        self.capacity = len(source.data.vertices)
        self.latches = {}
        self.last_frame: int | None = None
        self.world: np.ndarray | None = None
        self.radius = 0.0
        self.raw = scene.frame_start / scene.render.fps
        self.simulation = mw_particles.Simulation(_saved_particles(source), scene.render.fps)

    def _correction(self, depsgraph, anchor) -> np.ndarray:
        world = _world(depsgraph, anchor)
        key = anchor.session_uid
        if key not in self.latches:
            # A later correction needs this inverse. Reject a singular pose before latching.
            np.linalg.inv(world)
            translation, _, scale = Matrix(world.tolist()).decompose()
            self.latches[key] = translation, scale
            return np.eye(4)

        # A non-following NiBSParticleNode keeps its first translation and scale.
        # Later rotations are local, even when the parent rotates.
        local = world
        if anchor.parent:
            local = np.linalg.solve(_world(depsgraph, anchor.parent, parent_bone(anchor)), world)

        translation, scale = self.latches[key]
        effective = Matrix.LocRotScale(translation, Matrix(local.tolist()).to_quaternion(), scale)
        return np.asarray(effective) @ np.linalg.inv(world)

    def sample(self, depsgraph, entries=None) -> Sample:
        source = self.source

        # Render evaluation leaves the original RNA at the viewport's frame.
        rendering = depsgraph.mode == "RENDER"
        prop = (source.evaluated_get(depsgraph) if rendering else source).mw.particles
        emitter = source.mw.particles.emitter
        if not emitter:
            raise ValueError(preview.missing_emitter_error(prop))

        emitter_world = _world(depsgraph, emitter, prop.emitter_bone)
        segments, vertices = [], []
        if prop.controller_type == "NiBSPArrayController":
            # Array sources share Blender's hierarchy. Recover emitter-local coordinates
            # before applying any non-following anchor to the emitter itself.
            if entries is None:
                entries = array_entries(source, self.scene)
            segments, vertices = _array_sources(source, entries, depsgraph, emitter_world)

        pool_world = _world(depsgraph, source)
        pool_anchor = simulation.follow_anchor(source)
        emitter_anchor = simulation.follow_anchor(emitter, include_self=True)

        # Both objects can share an anchor. Sample its first pose exactly once.
        corrections = {}
        for anchor in (pool_anchor, emitter_anchor):
            if anchor and anchor not in corrections:
                corrections[anchor] = self._correction(depsgraph, anchor)

        if pool_anchor:
            pool_world = corrections[pool_anchor] @ pool_world
        if emitter_anchor:
            emitter_world = corrections[emitter_anchor] @ emitter_world

        emitter_to_pool = np.linalg.solve(pool_world, emitter_world)
        if not np.all(np.isfinite(emitter_to_pool)):
            raise ValueError("Emitter transform must be finite and invertible")

        emitter_state = emitter.evaluated_get(depsgraph) if rendering else emitter
        return Sample(
            self.scene.render.fps,
            graph.timing(prop, self.scene),
            prop,
            pool_world,
            emitter_to_pool[:3].tolist(),
            simulation.birth_rate(prop, self.capacity, scene=self.scene),
            not emitter_state.mw.flag_app_culled,
            segments,
            vertices,
        )

    def advance(self, depsgraph, entries=None) -> bool:
        # frame_set can visit several view layers. Scrubs and timeline wraps
        # sample a new pose but never ask the solver to reconstruct the gap.
        frame = self.scene.frame_current
        if frame == self.last_frame:
            return False

        inputs = self.sample(depsgraph, entries)
        controller = _controller(inputs, has_colors=attributes.ATTRIBUTE_COLOR in self.source.data.attributes)

        raw = self.raw
        if self.last_frame is not None:
            # Frame Step skips output frames, whereas a viewport jump is always one tick.
            ticks = frame - self.last_frame if depsgraph.mode == "RENDER" else 1
            raw += ticks / inputs.fps

        # Commit the frame and its display transform only after the solver accepts the tick.
        self.simulation.tick(controller, raw)
        self.raw = raw
        self.last_frame = frame
        self.radius = preview.base_radius(inputs.settings, inputs.timing)
        self.world = inputs.pool_world
        return True
