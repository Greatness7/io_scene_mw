"""Authored Morrowind particle chains, independent of any editor or generated simulation.

The Emitter and optional Timing nodes feed the pool, the Particles node. A dynamic pool
has two outputs, and each starts an ordered chain of effect nodes, one of modifiers
and one of colliders. Only reachable, unmuted effects take part in preview and export.
Refreshing a preview must leave this tree intact.
"""

import math
from typing import Any, NamedTuple

import bpy

from .attributes import is_editable, needs_copy
from ..properties.particle_properties import COLLIDER_TYPES, MODIFIER_TYPES


ACTIVE_FLAG = 0x0008
_TIMING_FLAGS_MASK = 0x000F

TREE = "MWParticleTree"
NODE = "MWParticleNode"

# Each chain's role, with the socket type that links its nodes. The pool output
# that starts a chain is named after its role in title case, as in "Modifiers".
CHAINS = {"modifiers": "NodeSocketColor", "colliders": "NodeSocketVector"}

# The nodes that feed the pool, with the socket type of each pool input.
SOURCES = {"Emitter": "NodeSocketVector", "Timing": "NodeSocketFloat"}
LABELS = {key: label for key, label, *_ in MODIFIER_TYPES + COLLIDER_TYPES}
COLORS = {
    "Emitter": (0.16, 0.27, 0.35),
    "Timing": (0.19, 0.23, 0.34),
    "Particles": (0.12, 0.30, 0.26),
    "modifiers": (0.29, 0.21, 0.36),
    "colliders": (0.36, 0.24, 0.16),
}


class Effects(NamedTuple):
    """The settings of each chain's unmuted effects, in wire order."""

    modifiers: tuple[Any, ...]
    colliders: tuple[Any, ...]


class ControllerError(ValueError):
    """A missing fixed node or pool input link, which Repair Controller can restore."""


class Timing(NamedTuple):
    """Effective controller settings in frames, shared by preview and export."""

    start_time: float
    stop_time: float
    controller_flags: int
    frequency: float = 1.0
    phase: float = 0.0
    reset_particle_system: bool = False
    static_bound: bool = False


def default_timing(prop, scene):
    # Only the low four bits belong to Timing. Keep array emission and any unknown flags.
    flags = (prop.controller_flags & ~_TIMING_FLAGS_MASK) | ACTIVE_FLAG
    return Timing(float(scene.frame_start), float(scene.frame_end), flags)


def authored_timing(prop, scene):
    start, stop = prop.start_time, prop.stop_time
    if prop.use_scene_range:
        start, stop = float(scene.frame_start), float(scene.frame_end)
    else:
        # Older blends could save a reversed range. Use the same fixed frame as NIF import.
        stop = max(start, stop)
    return Timing(
        start, stop, prop.controller_flags, prop.frequency, prop.phase, prop.reset_particle_system, prop.static_bound
    )


def _input_source(pool, name):
    socket = pool.inputs.get(name)
    if socket and socket.is_linked:
        link = socket.links[0]
        if not link.is_muted:
            return link.from_node
    return None


def timing_connected(tree):
    if tree is None:
        return False
    for pool in nodes_of(tree, "Particles"):
        source = _input_source(pool, "Timing")
        if source:
            return not source.mute and getattr(source, "role", "") == "Timing"
    return False


def timing(prop, scene):
    if timing_connected(prop.id_data.mw.particle_tree):
        return authored_timing(prop, scene)
    return default_timing(prop, scene)


def whole_frame_range(controller: Any) -> tuple[int, int] | None:
    """Allow float32 seconds-to-frames rounding, but keep fractional cycles independent."""
    start, stop = controller.start_time, controller.stop_time
    if not (math.isfinite(start) and math.isfinite(stop)):
        return None
    if abs(start - round(start)) > 1e-4 or abs(stop - round(stop)) > 1e-4:
        return None
    return round(start), round(stop)


def nodes_of(tree, role):
    return [node for node in tree.nodes if node.bl_idname == NODE and node.role == role]


def _single(tree, role):
    """Return the one unmuted node with a fixed role."""
    nodes = nodes_of(tree, role)
    if not nodes:
        raise ControllerError(f"Missing {role} node")
    if len(nodes) > 1:
        raise ValueError(f"Keep only one {role} node")
    if nodes[0].mute:
        raise ValueError(f"Unmute the {role} node")
    return nodes[0]


def paths(tree):
    """Return the effect chains in wire order, including muted nodes."""
    _, chains = _topology(tree)
    return chains


def _topology(tree):
    """Return the pool and effect nodes of each chain in wire order.

    Muted nodes stay in their chains, because topology edits must see them.
    Raises ValueError for a graph that preview and export can't follow.
    """
    if tree is None or tree.bl_idname != TREE:
        raise ValueError("Missing particle tree")

    pool = _single(tree, "Particles")
    chains = {role: [] for role in CHAINS}

    # A static pool has no outputs, and so no chains.
    if not pool.outputs:
        return pool, chains

    emitter = _single(tree, "Emitter")
    if _input_source(pool, "Emitter") != emitter:
        raise ControllerError("Emitter is not connected to Particles")

    nodes = nodes_of(tree, "Timing")
    if len(nodes) > 1:
        raise ValueError("Keep only one Timing node")
    timing_node = _input_source(pool, "Timing")
    if timing_node is not None and timing_node not in nodes:
        raise ValueError("Only Timing can connect to the Timing input")

    next_nodes = _next_nodes(tree, pool)

    # Walk every chain from its head, detached chains included. A cycle has no head
    # once Blender replaces the single incoming wire, so its nodes are the only link
    # targets the walk never reaches. Without this check, a loop closed onto the
    # first effect would pass for an empty chain.
    targets = set(next_nodes.values())
    visited = set()
    for output in next_nodes:
        if output.node in targets:
            continue

        # Detached chains participate in cycle detection, but only chains
        # starting at the pool reach preview and export.
        chain = chains[output.name.lower()] if output.node == pool else []
        while output in next_nodes:
            node = next_nodes[output]
            if node in visited:
                raise ValueError(f"Multiple paths to {node.name}")
            visited.add(node)
            chain.append(node)
            output = node.outputs[0]

    if targets != visited:
        raise ValueError(f"Cycle at {next(iter(targets - visited)).name}")
    return pool, chains


def _next_nodes(tree, pool):
    """Map each linked output socket to the effect node it feeds.

    Raises ValueError for a link that no chain allows, and for a branch.
    """

    # Blender allows fan-out and connections between different socket types.
    # A muted wire behaves like a disconnected wire, a muted node like a bypass.
    next_nodes = {}
    for link in tree.links:
        if link.is_muted or link.to_node == pool:
            continue

        source, target = link.from_node, link.to_node
        role = link.from_socket.name.lower() if source == pool else getattr(source, "role", "")
        compatible = role in CHAINS and target.bl_idname == NODE and target.role == role and len(target.outputs) == 1
        if not compatible:
            raise ValueError(f"Incompatible particle link from {source.name} to {target.name}")
        if link.from_socket in next_nodes:
            raise ValueError(f"Branch at {source.name}. Use one {role} chain")
        next_nodes[link.from_socket] = target
    return next_nodes


def editable_particle(context):
    ob = particle_object(context)
    return ob if ob is not None and is_editable(ob) else None


def particle_object(context):
    """Return the active object if it is a particle pool, otherwise None."""
    ob = context.active_object
    if ob is not None and ob.type == "MESH" and ob.mw.particles.enabled:
        return ob
    return None


def active_effects(ob):
    """Return the settings of the object's connected, unmuted effects, in wire order."""
    tree = ob.mw.particle_tree
    pool, chains = _topology(tree)
    if ob.mw.particles.controller_present and not pool.outputs:
        raise ControllerError("Particle controller requires a dynamic Particles node")
    return Effects(
        tuple(node.modifier for node in chains["modifiers"] if not node.mute),
        tuple(node.collider for node in chains["colliders"] if not node.mute),
    )


def _new_node(tree, role, location, label):
    node = tree.nodes.new(NODE)
    node.role = role
    node.name = node.label = label
    node.use_custom_color = True
    node.color = COLORS[role]
    node.select = False
    node.location = location
    return node


def repair_controller(tree, *, dynamic):
    """Recreate missing fixed nodes and link each source to its pool input.

    Never guesses which disconnected effects to activate, so a new pool starts with empty chains.
    """
    pools = nodes_of(tree, "Particles")
    if not dynamic:
        if not pools:
            _new_node(tree, "Particles", (-110, 60), "Static Particles")
        return

    if pools:
        pool = pools[0]
        if pool.label == "Static Particles":
            pool.label = "Particles"
    else:
        pool = _new_node(tree, "Particles", (-115, 220), "Particles")
    for role, socket in CHAINS.items():
        if role.title() not in pool.outputs:
            pool.outputs.new(socket, role.title())
    for role, socket in SOURCES.items():
        if role not in pool.inputs:
            pool.inputs.new(socket, role).hide_value = True

    _connect_source(tree, pool, "Emitter", 40, "Emission")


def _connect_source(tree, pool, role, y, output_name):
    sources = nodes_of(tree, role)
    if sources:
        source = sources[0]
    else:
        source = _new_node(tree, role, (pool.location.x - 275, pool.location.y + y), role)
        source.outputs.new(SOURCES[role], output_name)
    socket = pool.inputs[role]
    if _input_source(pool, role) != source:
        tree.links.new(source.outputs[0], socket)
    return source


def connect_timing(tree):
    """Reuse the detached node and its settings, or add one below the emitter."""
    pool = _single(tree, "Particles")
    if not pool.outputs:
        raise ValueError("Static particles have no controller")
    if len(nodes_of(tree, "Timing")) > 1:
        raise ValueError("Keep only one Timing node")
    node = _connect_source(tree, pool, "Timing", -260, "Time")
    node.mute = False
    return node


def create_tree(ob):
    # The stubs cannot enumerate node tree types registered by add-ons.
    groups: Any = bpy.data.node_groups
    tree = groups.new(ob.name, TREE)
    repair_controller(tree, dynamic=ob.mw.particles.controller_present)
    ob.mw.particle_tree = tree
    return tree


def append_effect(tree, role, kind):
    """Add an effect node of `kind` to the end of a chain, and return the node."""
    pool, chains = _topology(tree)
    if not pool.outputs:
        raise ValueError("A static pool cannot have particle effects")
    chain = chains[role]
    output = chain[-1].outputs[0] if chain else pool.outputs[role.title()]
    if output.is_linked:
        raise ValueError("Remove or unmute the link before appending an effect")

    node = _new_node(tree, role, _append_location(tree, chains, role, output), LABELS[kind])
    if role == "modifiers":
        node.modifier.modifier_type = kind
    else:
        node.collider.collider_type = kind
    socket = CHAINS[role]
    node.inputs.new(socket, "In").hide_value = True
    node.outputs.new(socket, "Next")
    tree.links.new(output, node.inputs[0])
    return node


def _append_location(tree, chains, role, output):
    """Place a new effect right of the node that feeds it, in its chain's row, clear of other nodes."""
    x = output.node.location.x + output.node.width + 49
    chain = chains[role]
    if chain:
        y = chain[-1].location.y
    elif role == "modifiers":
        y = 260
    else:
        # The colliders start a row below the modifiers. Leave room for a Bomb
        # with both XYZ stacks, or a longer color ramp.
        keys = max((len(node.modifier.color_keys) for node in chains["modifiers"]), default=0)
        y = min(-150, 100 - keys * 26)

    # Deleting a middle node can leave an entire detached chain in this row.
    while any(abs(node.location.x - x) < node.width + 20 and abs(node.location.y - y) < 120 for node in tree.nodes):
        x += 275
    return x, y


def effect_at(tree, role, index):
    """The connected effect node at `index` in a chain, for the index-based scripting operators."""
    chain = paths(tree)[role]
    if not 0 <= index < len(chain):
        raise ValueError(f"No particle {role[:-1]} exists at index {index}")
    return chain[index]


def move_effect(tree, node, direction):
    """Move a connected effect node by `direction` places along its chain.

    Returns False for a move past either end of the chain. Only the chain's own
    links change, so every other node stays.
    """
    role = node.role
    pool, chains = _topology(tree)
    chain = chains[role]
    index = chain.index(node)
    if not 0 <= index + direction < len(chain):
        return False

    # The relinked chain could end on another node, so a trailing link would change its source.
    if chain[-1].outputs[0].is_linked:
        raise ValueError("Remove or unmute the last link before moving an effect in this chain")

    # Unlink the whole chain, reorder the list, then link the chain again in its new order.
    for item in chain:
        tree.links.remove(item.inputs[0].links[0])
    chain.insert(index + direction, chain.pop(index))

    output = pool.outputs[role.title()]
    for item in chain:
        tree.links.new(output, item.inputs[0])
        output = item.outputs[0]
    return True


def remove_effect(tree, node):
    """Delete a connected effect node and link its neighbors, so the rest of its chain stays active."""
    pool, chains = _topology(tree)
    chain = chains[node.role]
    index = chain.index(node)
    upstream = pool.outputs[node.role.title()] if index == 0 else chain[index - 1].outputs[0]
    downstream = chain[index + 1].inputs[0] if index + 1 < len(chain) else None
    tree.nodes.remove(node)
    if downstream is not None:
        tree.links.new(upstream, downstream)


def ensure_tree(ob):
    """Return the object's particle tree, ready to edit.

    A tree that another object shares, or that comes from a library, is first
    replaced by a local copy.
    """
    if not is_editable(ob):
        raise ValueError("Make the particle object local before editing")
    tree = ob.mw.particle_tree
    if tree is None or tree.bl_idname != TREE:
        raise ValueError("Missing particle tree. Recover the original tree before editing")
    if needs_copy(tree):
        # An object duplicate inherits the pointer, including nested color keys.
        ob.mw.particle_tree = tree = tree.copy()
    return tree
