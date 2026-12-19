"""Deterministic layout for generated particle graphs, which needs no editor or operator.

Builders declare sections from left to right. Within each section, links decide the columns.
Never use Node.dimensions, because it stays zero until a UI has drawn the tree.
"""

from __future__ import annotations

from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from typing import Any

from .attributes import PREVIEW_PREFIX


SECTION_KEY = "mw_particle_section"

COLUMN_PITCH = 260.0  # Horizontal distance between columns inside a section.
SECTION_GAP = 160.0  # Space between neighbouring sections in the main flow.


def section(tree: Any, title: str, column: int) -> Any:
    """The frame named `title`, created at `column` on first use."""
    frame = tree.nodes.get(title)
    if frame is None:
        frame = tree.nodes.new("NodeFrame")
        frame.name = frame.label = title
        frame.label_size = 24
        frame.use_custom_color = True
        frame.color = (0.16, 0.23, 0.28)
        frame[SECTION_KEY] = column
    return frame


def _height(node: Any) -> float:
    if node.hide or node.type == "REROUTE":
        return 42.0
    inputs = [socket for socket in node.inputs if socket.enabled and not socket.hide and not socket.is_unavailable]
    outputs = [socket for socket in node.outputs if socket.enabled and not socket.hide and not socket.is_unavailable]

    # Extra room for dropdowns and expanded vector defaults, including in background mode.
    vectors = sum(socket.type == "VECTOR" and not socket.is_linked and not socket.hide_value for socket in inputs)
    return 100.0 + 24.0 * (len(inputs) + len(outputs)) + 60.0 * vectors


def arrange(tree: Any) -> None:
    """Lay out every section of `tree`, changing only presentation."""
    nodes = [node for node in tree.nodes if node.type != "FRAME"]
    incoming: dict[Any, list[Any]] = defaultdict(list)
    for link in tree.links:
        if link.from_node.parent == link.to_node.parent:
            incoming[link.to_node].append(link.from_node)

    x = 0.0
    frames = (node for node in tree.nodes if node.type == "FRAME" and SECTION_KEY in node)
    for frame in sorted(frames, key=lambda node: node[SECTION_KEY]):
        members = [node for node in nodes if node.parent == frame]
        frame.location = (x, 0.0)
        frame.select = False
        x += _arrange_section(frame, members, incoming) + SECTION_GAP


def _arrange_section(frame: Any, members: list[Any], incoming: dict[Any, list[Any]]) -> float:
    """Place nodes by link depth and return the section width."""
    parents = {node: incoming[node] for node in members}
    depths = _depths(frame, parents)
    columns: dict[int, list[Any]] = defaultdict(list)
    for node in members:
        _tidy(node)
        columns[depths[node]].append(node)

    for depth, column in sorted(columns.items()):
        # Keep upstream lanes stable instead of interleaving unrelated field chains.
        column.sort(
            key=lambda node: sum(p.location.y for p in parents[node]) / max(1, len(parents[node])),
            reverse=True,
        )
        y = -60.0
        for node in column:
            node.location = (40.0 + depth * COLUMN_PITCH, y)
            node.select = False
            y -= _height(node) + 36.0
    return (max(columns, default=0) + 1) * COLUMN_PITCH + 40.0


def _depths(frame: Any, parents: dict[Any, list[Any]]) -> dict[Any, int]:
    """The column of each section member, counted in links from the section's first nodes."""
    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError as error:
        raise ValueError(f"Cycle in particle layout section {frame.label}") from error

    depths: dict[Any, int] = {}
    for node in order:
        depths[node] = 1 + max((depths[parent] for parent in parents[node]), default=-1)

    # Right-align short feeder chains with their first consumer. In particular,
    # source attributes should sit beside their stores, not all at the far left.
    consumers: dict[Any, list[Any]] = defaultdict(list)
    for node, sources in parents.items():
        for parent in sources:
            consumers[parent].append(node)
    for node in reversed(order):
        if consumers[node]:
            depths[node] = min(depths[consumer] for consumer in consumers[node]) - 1
    return depths


def _tidy(node: Any) -> None:
    node.width = 200.0

    # Attribute names remain readable even when the mechanical store chain is collapsed.
    if node.bl_idname in {"GeometryNodeStoreNamedAttribute", "GeometryNodeInputNamedAttribute"}:
        name = node.inputs["Name"].default_value
        verb = "Write" if node.bl_idname == "GeometryNodeStoreNamedAttribute" else "Read"
        node.label = f"{verb} {name.removeprefix(PREVIEW_PREFIX)}"
        node.hide = True
    for socket in node.outputs:
        socket.hide = not socket.is_linked
    if node.type == "GROUP":
        for socket in node.inputs:
            socket.hide = not socket.is_linked
