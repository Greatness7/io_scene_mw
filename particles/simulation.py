"""Validate the saved particle pool and resolve its controller inputs."""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np

from . import attributes

IMPORT_PROBLEM_PREFIX = "Repair retained source problems before simulating:"


def animation_roots(ob: Any) -> list[Any]:
    """The NiBSAnimationNode and NiBSParticleNode ancestors of `ob`, nearest first."""
    roots = []
    parent = ob.parent
    while parent is not None:
        if parent.type == "EMPTY" and parent.mw.node_type in {"NiBSAnimationNode", "NiBSParticleNode"}:
            roots.append(parent)
        parent = parent.parent
    return roots


def needs_animated_root(ob: Any) -> bool:
    """Whether `ob` has animation roots but none is marked Animated, so particles placed in a cell never update."""
    roots = animation_roots(ob)
    return bool(roots) and not any(root.mw.flag_animated for root in roots)


def follow_anchor(ob: Any, *, include_self: bool = False) -> Any | None:
    """The nearest NiBSParticleNode above `ob` with Follow Parent cleared, or None.

    Pass `include_self` to consider `ob` itself first.
    """
    current = ob if include_self else ob.parent
    while current is not None:
        if current.type == "EMPTY" and current.mw.node_type == "NiBSParticleNode" and not current.mw.flag_follow:
            return current
        current = current.parent
    return None


def birth_rate(prop: Any, count: int, *, scene: Any = None) -> float:
    """Particles per second for a pool of `count` slots.

    Without an explicit rate, the controller spreads the pool over one lifespan, or over the emission
    interval when its time range is shorter than a lifespan. Those times are in frames.
    """
    if prop.use_birth_rate:
        rate = prop.birth_rate
    else:
        if scene is None:
            scene = bpy.context.scene
        duration = prop.birth_duration(scene)
        if duration <= 0:
            raise ValueError("Derived birth rate requires a positive lifespan or emission interval")
        rate = count * scene.render.fps / duration
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("Birth rate must be finite and nonnegative")
    return rate


def validate_source(ob: Any, source: dict[str, np.ndarray]) -> None:
    """Check the saved records. Transforms must wait for the evaluated pose."""
    prop = ob.mw.particles
    count = len(ob.data.vertices)

    if prop.import_problem:
        raise ValueError(f"{IMPORT_PROBLEM_PREFIX} {', '.join(prop.import_problem.splitlines())}")
    if prop.particle_record_count != count or not 0 <= prop.num_active <= count:
        raise ValueError("Particle records and active count must agree with the allocated pool")
    for name in attributes.required_attributes(prop):
        if name not in source:
            raise ValueError(f"Source pool is missing the {name} vertex attribute")
    generations = source[attributes.ATTRIBUTE_GENERATION][: prop.num_active]
    if not attributes.fits_ushort(generations):
        raise ValueError("Saved particle generations must be between 0 and 65535")

    active = source[attributes.ATTRIBUTE_ACTIVE]
    if not np.array_equal(active, attributes.active_mask(prop, count)):
        raise ValueError("The source active mask must be a dense prefix")

    spawn_parameters = (prop.spawn_percentage, prop.spawned_speed_chaos, prop.spawned_direction_chaos)
    if prop.spawn_on_death and not np.all(np.isfinite(spawn_parameters)):
        raise ValueError("Descendant spawning parameters must be finite")
