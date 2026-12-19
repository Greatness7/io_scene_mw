"""Camera-facing sprites for the live solver and static source pools."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import bpy
import numpy as np

from . import attributes, layout


BUFFER_KEY = "mw_particle_buffer"
_GROUP_KEY = "mw_particle_billboards"


class Graph:
    """Build the display nodes and group them by task in the modifier editor."""

    def __init__(self, tree: Any):
        self.tree = tree
        self.frame = None

    def section(self, title: str, column: int) -> None:
        self.frame = layout.section(self.tree, title, column)

    def node(self, kind: str, inputs=None, **properties: Any) -> Any:
        node = self.tree.nodes.new(kind)
        node.parent = self.frame
        for key, value in properties.items():
            setattr(node, key, value)

        # Properties such as data_type determine which sockets exist.
        if inputs:
            for key, value in inputs.items():
                self.put(node.inputs[key], value)
        return node

    def put(self, socket: Any, value: Any) -> None:
        """Link `value` into `socket` when it is a socket, or else make it the socket's default."""
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def named(self, name: str, dtype: str) -> Any:
        node = self.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=dtype)
        return node.outputs["Attribute"]

    def sample(self, geometry: Any, dtype: str, value: Any, index: Any) -> Any:
        inputs = {"Geometry": geometry, "Value": value, "Index": index}
        node = self.node("GeometryNodeSampleIndex", inputs, data_type=dtype, domain="POINT", clamp=False)
        return node.outputs["Value"]

    def uniform_scale(self, radius: Any) -> Any:
        return self.node("ShaderNodeCombineXYZ", {0: radius, 1: radius, 2: radius}).outputs[0]

    def vector_math(self, operation: str, a: Any, b: Any) -> Any:
        inputs = {0: a, "Scale" if operation == "SCALE" else 1: b}
        return self.node("ShaderNodeVectorMath", inputs, operation=operation).outputs["Vector"]

    def relative_transform(self, origin, target, *, label=""):
        inverse = self.node("FunctionNodeInvertMatrix", {"Matrix": origin}).outputs["Matrix"]
        return self.node("FunctionNodeMatrixMultiply", {0: inverse, 1: target}, label=label).outputs["Matrix"]

    def object_world(self, ob: Any, *, label: str = "") -> Any:
        info = self.node("GeometryNodeObjectInfo", {"Object": ob}, transform_space="ORIGINAL", label=label)
        return info.outputs["Transform"]

    def self_world(self) -> Any:
        ob = self.node("GeometryNodeSelfObject").outputs["Self Object"]
        return self.object_world(ob, label="Particle world transform")


def _quads(mesh, capacity):
    """One disconnected quad per slot. Its four vertex positions are the unit corner offsets."""
    corners = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], dtype=np.float32)
    mesh.vertices.add(capacity * 4)
    mesh.vertices.foreach_set("co", np.tile(corners.ravel(), capacity))
    mesh.loops.add(capacity * 4)
    mesh.loops.foreach_set("vertex_index", np.arange(capacity * 4, dtype=np.intc))
    mesh.polygons.add(capacity)
    mesh.polygons.foreach_set("loop_start", np.arange(0, capacity * 4, 4, dtype=np.intc))
    mesh.update(calc_edges=True)

    uv = mesh.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", np.tile(((corners[:, :2] + 1) * 0.5).ravel(), capacity))


def _tree(name: str) -> Any:
    # Blender registers GeometryNodeTree dynamically.
    groups: Any = bpy.data.node_groups
    return groups.new(name, "GeometryNodeTree")


def _billboards():
    """Only the wrapper owns object references. All pools share this stateless group."""
    for group in bpy.data.node_groups:
        if group.get(_GROUP_KEY) == 1 and not group.library:
            return group

    tree = _tree("MW Particle Billboards")
    for name, kind in (
        ("Quads", "Geometry"),
        ("Center", "Vector"),
        ("Scale", "Vector"),
        ("Color", "Color"),
        ("Active", "Bool"),
    ):
        tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + kind)
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    g = Graph(tree)
    g.section("Particle slots", 0)
    inputs = g.node("NodeGroupInput").outputs
    g.section("Face the active camera", 1)
    camera = g.node("GeometryNodeInputActiveCamera").outputs["Active Camera"]
    relative = g.relative_transform(g.self_world(), g.object_world(camera))
    rotation = g.node("FunctionNodeSeparateTransform", {"Transform": relative}, label="Camera in particle space")

    g.section("Place corners", 2)
    corner = g.node("GeometryNodeInputPosition").outputs[0]
    scaled = g.vector_math("MULTIPLY", corner, inputs["Scale"])
    offset = g.node("FunctionNodeRotateVector", {"Vector": scaled, "Rotation": rotation.outputs["Rotation"]})
    place = g.node(
        "GeometryNodeSetPosition",
        {
            "Geometry": inputs["Quads"],
            "Position": inputs["Center"],
            "Offset": offset.outputs["Vector"],
        },
    )

    # Resolve every field before deleting slots. A static pool's active mask can have holes.
    g.section("Active sprites", 3)
    colored = g.node(
        "GeometryNodeStoreNamedAttribute",
        {"Geometry": place.outputs["Geometry"], "Name": attributes.ATTRIBUTE_COLOR, "Value": inputs["Color"]},
        data_type="FLOAT_COLOR",
        domain="POINT",
    )
    inactive = g.node("FunctionNodeBooleanMath", {0: inputs["Active"]}, operation="NOT").outputs[0]
    delete = g.node(
        "GeometryNodeDeleteGeometry", {"Geometry": colored.outputs["Geometry"], "Selection": inactive}, domain="POINT"
    )
    g.node("NodeGroupOutput", {"Geometry": delete.outputs["Geometry"]})
    layout.arrange(tree)
    tree[_GROUP_KEY] = 1
    return tree


def _init_live_attributes(mesh, anchored):
    for name, kind in (
        (attributes.ATTRIBUTE_PREVIEW_CENTER, "FLOAT_VECTOR"),
        (attributes.ATTRIBUTE_PREVIEW_SIZE, "FLOAT"),
        (attributes.ATTRIBUTE_PREVIEW_COLOR, "FLOAT_COLOR"),
        (attributes.ATTRIBUTE_ACTIVE, "BOOLEAN"),
    ):
        mesh.attributes.new(name, kind, "POINT")
    if anchored:
        mesh.attributes.new(attributes.ATTRIBUTE_PREVIEW_WORLD, "FLOAT4X4", "POINT")


def _live_fields(g, geometry, anchored):
    center = g.named(attributes.ATTRIBUTE_PREVIEW_CENTER, "FLOAT_VECTOR")
    radius = g.named(attributes.ATTRIBUTE_PREVIEW_SIZE, "FLOAT")

    if anchored:
        # Every slot uses the same matrix. Read it once before deleting inactive points.
        world = g.sample(geometry, "FLOAT4X4", g.named(attributes.ATTRIBUTE_PREVIEW_WORLD, "FLOAT4X4"), 0)
        current = g.self_world()
        local = g.relative_transform(current, world, label="Anchored to Blender local")
        center = g.node("FunctionNodeTransformPoint", {"Vector": center, "Transform": local}).outputs["Vector"]

        # A non-following anchor keeps its original world scale.
        anchored_scale = g.node("FunctionNodeSeparateTransform", {"Transform": world})
        current_scale = g.node("FunctionNodeSeparateTransform", {"Transform": current})
        ratio = g.vector_math("DIVIDE", anchored_scale.outputs["Scale"], current_scale.outputs["Scale"])
        scale = g.vector_math("SCALE", ratio, radius)
    else:
        scale = g.uniform_scale(radius)

    color = g.named(attributes.ATTRIBUTE_PREVIEW_COLOR, "FLOAT_COLOR")
    return center, scale, color, g.named(attributes.ATTRIBUTE_ACTIVE, "BOOLEAN")


def _static_fields(g, source):
    # Four consecutive quad corners share one source vertex and its attributes.
    points = g.node("NodeGroupInput").outputs["Geometry"]
    index = g.node("GeometryNodeInputIndex").outputs[0]
    slot = g.node("FunctionNodeIntegerMath", {0: index, 1: 4}, operation="DIVIDE").outputs[0]

    center = g.sample(points, "FLOAT_VECTOR", g.node("GeometryNodeInputPosition").outputs[0], slot)
    size = g.sample(points, "FLOAT", g.named(attributes.ATTRIBUTE_SIZE, "FLOAT"), slot)
    radius = g.node("ShaderNodeMath", {0: size, 1: source.mw.particles.particle_radius}, operation="MULTIPLY").outputs[0]
    color = (1.0, 1.0, 1.0, 1.0)
    if attributes.ATTRIBUTE_COLOR in source.data.attributes:
        color = g.sample(points, "FLOAT_COLOR", g.named(attributes.ATTRIBUTE_COLOR, "FLOAT_COLOR"), slot)
    active = g.sample(points, "BOOLEAN", g.named(attributes.ATTRIBUTE_ACTIVE, "BOOLEAN"), slot)
    return center, g.uniform_scale(radius), color, active


def attach_static(source, name, material):
    def fields(g, mesh, geometry):
        return _static_fields(g, source)

    return _attach(source, name, material, "MW Static Particle", fields)


def attach_live(source, name, material, *, dependencies, anchored):
    def fields(g, mesh, geometry):
        _init_live_attributes(mesh, anchored)

        # Even disconnected nodes keep hidden emitters in Blender's dependency graph.
        for target, bone in dependencies:
            if bone:
                g.node(
                    "GeometryNodeBoneInfo",
                    {"Armature": target, "Bone Name": bone},
                    transform_space="ORIGINAL",
                    label="Live emitter pose",
                )
            else:
                g.object_world(target, label="Live transform")
        return _live_fields(g, geometry, anchored)

    return _attach(source, name, material, "MW Live Particle", fields)


def _attach(source, name, material, prefix, build_fields):
    """Attach a local wrapper and an unlinked quad buffer, leaving the NIF mesh untouched."""
    with ExitStack() as rollback:
        mesh = bpy.data.meshes.new(f"{prefix} Mesh")
        rollback.callback(bpy.data.meshes.remove, mesh)
        _quads(mesh, len(source.data.vertices))
        buffer = bpy.data.objects.new(f"{prefix} Buffer", mesh)
        rollback.callback(bpy.data.objects.remove, buffer)

        tree = _tree(f"{source.name} MW Particle Sprites")
        rollback.callback(bpy.data.node_groups.remove, tree)
        tree[BUFFER_KEY] = buffer
        tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

        g = Graph(tree)
        g.section("Particle data", 0)
        info = g.node("GeometryNodeObjectInfo", {"Object": buffer}, transform_space="ORIGINAL")
        geometry = info.outputs["Geometry"]
        center, scale, color, active = build_fields(g, mesh, geometry)

        g.section("Billboards", 1)
        group = g.node(
            "GeometryNodeGroup",
            {"Quads": geometry, "Center": center, "Scale": scale, "Color": color, "Active": active},
            node_tree=_billboards(),
        )
        assign = g.node("GeometryNodeSetMaterial", {"Geometry": group.outputs["Geometry"], "Material": material})
        g.node("NodeGroupOutput", {"Geometry": assign.outputs["Geometry"]})
        layout.arrange(tree)

        display = source.modifiers.new(name=name, type="NODES")
        rollback.callback(source.modifiers.remove, display)
        display.node_group = tree

        # Blender can reject an assignment without raising an exception.
        if display.node_group != tree:
            raise RuntimeError("Cannot attach the particle display to this object")

        # Only a fully attached modifier takes ownership of the temporary data.
        rollback.pop_all()
        return display


def remove_tree(tree):
    if tree.users:
        return
    buffer = tree.get(BUFFER_KEY)
    bpy.data.node_groups.remove(tree)
    if buffer is not None and not buffer.users:
        mesh = buffer.data
        bpy.data.objects.remove(buffer)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)


def write(mesh, positions, sizes, colors, active, world):
    # Keep the entire graph on the point domain. Adapting face fields to vertices in
    # Blender took longer than broadcasting each particle to its four corners here.
    fields = mesh.attributes
    fields[attributes.ATTRIBUTE_PREVIEW_CENTER].data.foreach_set(
        "vector", np.repeat(positions.reshape(-1, 3), 4, axis=0).ravel()
    )
    fields[attributes.ATTRIBUTE_PREVIEW_SIZE].data.foreach_set("value", np.repeat(sizes, 4))
    fields[attributes.ATTRIBUTE_PREVIEW_COLOR].data.foreach_set("color", np.repeat(colors.reshape(-1, 4), 4, axis=0).ravel())
    fields[attributes.ATTRIBUTE_ACTIVE].data.foreach_set("value", np.repeat(active, 4))
    if world is not None:
        # RNA takes columns. Keep the full matrix, including shear from scaled parents.
        fields[attributes.ATTRIBUTE_PREVIEW_WORLD].data[0].value = world.T.tolist()
    mesh.update()
