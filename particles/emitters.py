"""Array-emitter discovery and frame-independent transform signatures for particle previews."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterator
from typing import Any, Literal, NamedTuple

import bpy
import numpy as np

from ..conversion import blender_compat, bone_axes


# Segment endpoints are identified by object and optional bone at each end.
ArrayEmitterKind = Literal["vertices", "segment"]

# An object with an empty bone name, or a pose bone of an armature object.
_Node = tuple[Any, str]


class ArrayEmitter(NamedTuple):
    """One resolved NiBSPArrayController emitter candidate in traversal order."""

    kind: ArrayEmitterKind
    bl_object: Any
    bone: str = ""
    parent_object: Any = None
    parent_bone: str = ""


# Pose bones have no delta transforms.
_BONE_TRANSFORM_PATHS = (
    ("location", 3),
    ("rotation_euler", 3),
    ("rotation_quaternion", 4),
    ("rotation_axis_angle", 4),
    ("scale", 3),
)
_OBJECT_TRANSFORM_PATHS = (
    *_BONE_TRANSFORM_PATHS,
    ("delta_location", 3),
    ("delta_rotation_euler", 3),
    ("delta_rotation_quaternion", 4),
    ("delta_scale", 3),
)


def at_vertices(prop: Any) -> bool:
    """Whether the array controller emits from mesh vertices rather than node segments."""
    return prop.flag_array_emission == "VERTICES"


def _is_node(bl_object: Any) -> bool:
    """Whether the object is a NiNode. A switch null-slot marker is not."""
    return bl_object.type == "ARMATURE" or (bl_object.type == "EMPTY" and not bl_object.mw.is_switch_null)


def _parent_node(bl_object: Any) -> _Node:
    parent = bl_object.parent
    if parent is not None and parent.type == "ARMATURE" and bl_object.parent_type == "BONE" and bl_object.parent_bone:
        return parent, bl_object.parent_bone
    return parent, ""


def _authored_children(scene: Any) -> dict[_Node, list[_Node]]:
    """The children of every object and pose bone: bones first, then objects in scene collection-link order.

    Scene order is the authored order that switch and export handling use, never Blender's
    alphabetical `Object.children` order. Export attaches bones before bone-parented objects,
    so the reversed walk visits the objects first.
    """
    children: dict[_Node, list[_Node]] = defaultdict(list)
    objects = list(scene.collection.all_objects)
    for bl_object in objects:
        if bl_object.type == "ARMATURE":
            for bone in bl_object.pose.bones:
                parent_bone = bone.parent.name if bone.parent is not None else ""
                children[(bl_object, parent_bone)].append((bl_object, bone.name))
    for bl_object in objects:
        children[_parent_node(bl_object)].append((bl_object, ""))
    return children


def _walk(children: dict[_Node, list[_Node]], node: _Node, parent: _Node | None) -> Iterator[tuple[_Node, _Node | None]]:
    """Yield `node` and everything below it, each with its parent, as the engine visits them.

    The engine visits a parent before its children and each sibling list in reverse. It descends
    only through nodes and bones, so a mesh or a switch null slot ends its branch.
    """
    yield node, parent
    bl_object, bone = node
    if bone or _is_node(bl_object):
        for child in reversed(children.get(node, [])):
            yield from _walk(children, child, node)


def _emitter_bone(bl_object: Any, name: str) -> Any:
    if bl_object.type != "ARMATURE":
        raise ValueError(f"Emitter bone '{name}' requires an armature object")
    bone = bl_object.pose.bones.get(name)
    if bone is None:
        raise ValueError(f"Emitter bone '{name}' does not exist")
    return bone


def array_emitters(prop: Any, *, scene: Any = None) -> list[ArrayEmitter]:
    """The emitters below the controller's emitter, in the engine's traversal order.

    Node mode lists every node and bone below the emitter as a segment from its parent, leaving
    out the emitter itself. Vertex mode lists every mesh, including an emitter that is a mesh.
    """
    root = prop.emitter
    if root is None:
        return []
    if prop.emitter_bone:
        _emitter_bone(root, prop.emitter_bone)

    vertex_mode = at_vertices(prop)
    children = _authored_children(scene if scene is not None else bpy.context.scene)
    emitters: list[ArrayEmitter] = []
    for (bl_object, bone), parent in _walk(children, (root, prop.emitter_bone), None):
        if vertex_mode:
            if bl_object.type == "MESH":
                emitters.append(ArrayEmitter(kind="vertices", bl_object=bl_object))
            continue
        if parent is None or not (bone or _is_node(bl_object)):
            continue

        parent_object, parent_bone = parent
        emitters.append(ArrayEmitter("segment", bl_object, bone, parent_object, parent_bone))
    return emitters


def emitter_world_matrix(bl_object: Any, bone_name: str = "") -> np.ndarray:
    """Return the NIF-space world transform of `bl_object`, or of `bone_name` within an armature."""
    world = np.asarray(bl_object.matrix_world, dtype=np.float64)
    if bone_name:
        bone = _emitter_bone(bl_object, bone_name)
        world = world @ np.asarray(bone.matrix, dtype=np.float64) @ bone_axes.export_axis_correction(bone_name)
    return world


def _vertex_positions(mesh: Any) -> np.ndarray:
    positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions


def vertex_positions(pool: Any, emitter: Any) -> np.ndarray:
    """Read mesh-local positions for this sample. Rust transforms the selected vertex at birth."""

    # Emitting from a particle pool could make a Geometry Nodes dependency cycle.
    if emitter == pool or emitter.mw.particles.enabled:
        raise ValueError(f"Array emitter '{emitter.name}' is a particle pool. Particle emitters are not supported yet")
    if emitter.modifiers or emitter.data.shape_keys is not None:
        raise ValueError(f"Array emitter '{emitter.name}' must be a static mesh without modifiers or shape keys")
    if not emitter.data.vertices:
        raise ValueError(f"Array emitter '{emitter.name}' has no vertices")
    points = _vertex_positions(emitter.data)
    if not np.all(np.isfinite(points)):
        raise ValueError(f"Array emitter '{emitter.name}' has non-finite vertices")
    return points.reshape(-1, 3)


def _transform_property(path: str, prefix: str, allowed: set[str]) -> str | None:
    """The transform property that an animation data path drives, or None for any other path."""
    if not path.startswith(prefix):
        return None
    name = path[len(prefix) :]
    return name if name in allowed else None


def _fcurve_points(fcurve: Any) -> list[Any]:
    return [
        (
            float(keyframe.co[0]),
            float(keyframe.co[1]),
            keyframe.interpolation,
            float(keyframe.handle_left[0]),
            float(keyframe.handle_left[1]),
            float(keyframe.handle_right[0]),
            float(keyframe.handle_right[1]),
        )
        for keyframe in fcurve.keyframe_points
    ]


def _active_strips(anim_data: Any) -> Iterator[tuple[Any, Any]]:
    """The unmuted NLA strips that play an action, with their tracks."""
    if not anim_data.use_nla:
        return
    for track in anim_data.nla_tracks:
        if track.mute:
            continue
        for strip in track.strips:
            if not strip.mute and strip.action is not None:
                yield track, strip


def animated_paths(owner: Any) -> set[str]:
    """RNA properties that can change during playback without a user edit."""
    anim_data = owner.animation_data
    if anim_data is None:
        return set()
    curves = list(blender_compat.get_fcurves(anim_data))
    curves.extend(anim_data.drivers)
    for _, strip in _active_strips(anim_data):
        curves.extend(blender_compat.action_fcurves(strip.action))
    return {curve.data_path for curve in curves if not curve.mute}


def _animation_signature(target: Any, anim_data: Any, prefix: str, paths: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    """The static values of `target`'s transform channels, and the curves, NLA strips and drivers that animate the rest.

    `prefix` picks out one pose bone's channels in its armature's animation data.
    """
    allowed = {name for name, _ in paths}
    animated: set[tuple[str, int]] = set()
    curves: list[Any] = []
    nla: list[Any] = []
    drivers: list[Any] = []

    def record_fcurves(fcurves: Any, tag: str) -> None:
        for fcurve in fcurves:
            if fcurve.mute or not len(fcurve.keyframe_points):
                continue
            name = _transform_property(fcurve.data_path, prefix, allowed)
            if name is None:
                continue
            animated.add((name, int(fcurve.array_index)))
            curves.append((tag, name, int(fcurve.array_index), fcurve.extrapolation, _fcurve_points(fcurve)))

    if anim_data is not None:
        record_fcurves(blender_compat.get_fcurves(anim_data), "action")
        for track, strip in _active_strips(anim_data):
            nla.append(
                (
                    track.name,
                    strip.name,
                    strip.action.name_full,
                    float(strip.frame_start),
                    float(strip.frame_end),
                    float(strip.action_frame_start),
                    float(strip.action_frame_end),
                    float(strip.scale),
                    float(strip.repeat),
                    float(strip.influence),
                    strip.blend_type,
                )
            )
            record_fcurves(blender_compat.action_fcurves(strip.action), f"nla:{track.name}:{strip.name}")

        for fcurve in anim_data.drivers:
            if fcurve.mute:
                continue
            name = _transform_property(fcurve.data_path, prefix, allowed)
            if name is None:
                continue
            animated.add((name, int(fcurve.array_index)))
            drivers.append((name, int(fcurve.array_index), fcurve.driver.type, fcurve.driver.expression))

    curves.sort()
    drivers.sort()
    return {"static": _static_channels(target, paths, animated), "curves": curves, "nla": nla, "drivers": drivers}


def _static_channels(
    target: Any, paths: tuple[tuple[str, int], ...], animated: set[tuple[str, int]]
) -> dict[str, list[float | None]]:
    """Each transform channel's current value, or None where animation drives it."""
    static: dict[str, list[float | None]] = {}
    for name, width in paths:
        raw = getattr(target, name)
        static[name] = [None if (name, index) in animated else float(raw[index]) for index in range(width)]
    return static


def _constraints_signature(constraints: Any) -> list[Any]:
    signature = []
    for constraint in constraints:
        if constraint.mute:
            continue

        # Only some constraint types have a target.
        target = getattr(constraint, "target", None)
        signature.append(
            (
                constraint.type,
                constraint.name,
                float(constraint.influence),
                target.name_full if target is not None else None,
                getattr(constraint, "subtarget", ""),
            )
        )
    return signature


def _pose_bone_chain_signature(armature: Any, bone_name: str) -> list[Any]:
    """The signature of a pose bone and each of its parent bones, from the bone up."""

    # A bad emitter bone must still fingerprint, since Refresh reports it.
    if armature.type != "ARMATURE":
        return []
    bone = armature.pose.bones.get(bone_name)
    if bone is None:
        return [{"missing_bone": bone_name}]

    chain = []
    current = bone
    while current is not None:
        prefix = f'pose.bones["{bpy.utils.escape_identifier(current.name)}"].'
        chain.append(
            {
                "bone": current.name,
                "rotation_mode": current.rotation_mode,
                "rest": np.asarray(current.bone.matrix_local, dtype=np.float64).tolist(),
                **_animation_signature(current, armature.animation_data, prefix, _BONE_TRANSFORM_PATHS),
                "constraints": _constraints_signature(current.constraints),
            }
        )
        current = current.parent
    return chain


def local_transform_signature(ob: Any, bone_name: str = "") -> tuple[Any, ...]:
    """Authored channels that invalidate saved births, independent of the object's name and parents."""
    channels = _animation_signature(ob, ob.animation_data, "", _OBJECT_TRANSFORM_PATHS)
    bones = _pose_bone_chain_signature(ob, bone_name) if bone_name else None
    return channels["static"], channels["curves"], bones


def transform_signature(bl_object: Any, bone_name: str = "") -> list[Any]:
    """A frame-independent signature of everything that places `bl_object`, or its pose bone, in the world.

    It runs from the object up to its root. Each step records static transform values and the
    animation that drives the others, never values at the current frame, so playback leaves the
    signature alone while edits change it.
    """
    chain: list[Any] = []
    current = bl_object
    current_bone = bone_name

    while current is not None:
        entry: dict[str, Any] = {
            "object": current.name_full,
            "node_type": current.mw.node_type if current.type == "EMPTY" else current.type,
            "flags": int(current.mw.object_flags),
            "rotation_mode": current.rotation_mode,
            "parent_type": current.parent_type,
            "parent_bone": current.parent_bone if current.parent_type == "BONE" else "",
            "parent_inverse": np.asarray(current.matrix_parent_inverse, dtype=np.float64).tolist(),
            **_animation_signature(current, current.animation_data, "", _OBJECT_TRANSFORM_PATHS),
            "constraints": _constraints_signature(current.constraints),
        }
        if current_bone:
            entry["bone_chain"] = _pose_bone_chain_signature(current, current_bone)
            # Re-enabling a rig lets older Blender versions retry a failed pose sample.
            entry["hide_viewport"] = current.hide_viewport
        chain.append(entry)

        current_bone = current.parent_bone if current.parent is not None and current.parent_type == "BONE" else ""
        current = current.parent
    return chain


def input_values(prop: Any, *, scene: Any) -> list[dict[str, Any]]:
    """The array emitters as JSON values for the preview's input fingerprint.

    The values cover emitter order, segment and bone endpoints, and vertex sources, but nothing
    that changes from frame to frame.
    """
    values = []
    for entry in array_emitters(prop, scene=scene):
        emitter = entry.bl_object
        value: dict[str, Any] = {
            "kind": entry.kind,
            "object": emitter.name_full,
            "bone": entry.bone,
            "transform": transform_signature(emitter, entry.bone),
        }

        if entry.parent_object is not None:
            value["parent_object"] = entry.parent_object.name_full
            value["parent_bone"] = entry.parent_bone
            value["parent_transform"] = transform_signature(entry.parent_object, entry.parent_bone)

        if entry.kind == "vertices":
            value["vertices"] = hashlib.sha256(_vertex_positions(emitter.data).tobytes()).hexdigest()

            # Removing these can make an invalid vertex emitter usable again.
            value["modifiers"] = [(modifier.name, modifier.type) for modifier in emitter.modifiers]
            value["shape_keys"] = emitter.data.shape_keys is not None
        values.append(value)
    return values
