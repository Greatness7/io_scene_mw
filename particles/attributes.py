"""Names and small Blender data helpers shared by particle import, preview, and export."""

from __future__ import annotations

from typing import Any, NamedTuple

import bpy
import numpy as np


ATTRIBUTE_ACTIVE = "mw_active"
ATTRIBUTE_VELOCITY = "mw_velocity"
ATTRIBUTE_AGE = "mw_age"
ATTRIBUTE_LIFESPAN = "mw_lifespan"
ATTRIBUTE_LAST_UPDATE = "mw_last_update"
ATTRIBUTE_GENERATION = "mw_generation"
ATTRIBUTE_VERTEX_INDEX = "mw_vertex_index"
ATTRIBUTE_SIZE = "mw_size"
ATTRIBUTE_COLOR = "Particle Col"
ATTRIBUTE_NORMAL = "mw_normal"

# Every derived attribute that the preview owns starts with this prefix. Source attributes never do.
PREVIEW_PREFIX = "mw_preview_"
ATTRIBUTE_PREVIEW_CENTER = "mw_preview_center"
ATTRIBUTE_PREVIEW_SIZE = "mw_preview_size"
ATTRIBUTE_PREVIEW_COLOR = "mw_preview_color"
ATTRIBUTE_PREVIEW_WORLD = "mw_preview_world_transform"

# The type of each source attribute, which is always a POINT attribute. The color and normal arrays are optional.
SOURCE_TYPES = {
    ATTRIBUTE_ACTIVE: "BOOLEAN",
    ATTRIBUTE_VELOCITY: "FLOAT_VECTOR",
    ATTRIBUTE_AGE: "FLOAT",
    ATTRIBUTE_LIFESPAN: "FLOAT",
    ATTRIBUTE_LAST_UPDATE: "FLOAT",
    ATTRIBUTE_GENERATION: "INT",
    ATTRIBUTE_VERTEX_INDEX: "INT",
    ATTRIBUTE_SIZE: "FLOAT",
    ATTRIBUTE_COLOR: "FLOAT_COLOR",
    ATTRIBUTE_NORMAL: "FLOAT_VECTOR",
}


OPTIONAL_ATTRIBUTES = (ATTRIBUTE_COLOR, ATTRIBUTE_NORMAL)
REQUIRED_ATTRIBUTES = tuple(name for name in SOURCE_TYPES if name not in OPTIONAL_ATTRIBUTES)


def required_attributes(prop: Any) -> tuple[str, ...]:
    # Static pools have no controller records. Only their active mask and sizes are required.
    if prop.controller_present:
        return REQUIRED_ATTRIBUTES
    return ATTRIBUTE_ACTIVE, ATTRIBUTE_SIZE


def active_count(prop: Any) -> int:
    # Without a controller, the geometry's own count says which particles are drawn.
    return prop.num_active if prop.controller_present else prop.data_num_active


def active_mask(prop: Any, count: int) -> np.ndarray:
    return np.arange(count) < active_count(prop)


def fits_ushort(values: np.ndarray) -> bool:
    return not np.any((values < 0) | (values > 65535))


def source_problem(mesh: Any, name: str) -> str:
    """Why the source attribute `name` can't be used, or an empty string when it can or is absent.

    Convert Attribute in the Attributes panel can change a source attribute's type or domain.
    """
    attribute = mesh.attributes.get(name)
    data_type = SOURCE_TYPES[name]
    if attribute is None or (attribute.domain == "POINT" and attribute.data_type == data_type):
        return ""
    types: Any = bpy.types.Attribute.bl_rna.properties["data_type"]
    type_name = types.enum_items[data_type].name
    return f"{name} must be a vertex attribute of type {type_name}"


def source_problems(mesh: Any) -> list[str]:
    """`source_problem` for every source attribute, leaving out the ones that can be used."""
    return [problem for name in SOURCE_TYPES if (problem := source_problem(mesh, name))]


def is_editable(owner: Any) -> bool:
    """Blender 3.6 has no ID.is_editable. User overrides are local, system overrides are read-only."""
    if hasattr(owner, "is_editable"):
        return owner.is_editable
    override = owner.override_library
    return owner.library is None and (override is None or not override.is_system_override)


def needs_copy(data: Any) -> bool:
    """Ignore the fake user when checking whether another object shares the data."""
    return data.users > 1 + int(data.use_fake_user) or not is_editable(data)


def _unique_mesh(ob: Any) -> Any:
    if needs_copy(ob.data):
        ob.data = ob.data.copy()
    return ob.data


def ensure_colors(ob: Any) -> None:
    """Allocate the game's optional color array on an explicit authoring action."""
    mesh = ob.data
    if problem := source_problem(mesh, ATTRIBUTE_COLOR):
        raise ValueError(problem)
    if ATTRIBUTE_COLOR in mesh.attributes:
        return

    # Other users of a shared mesh would get the colours too, and a linked mesh can't be edited.
    mesh = _unique_mesh(ob)

    initial = np.asarray(ob.mw.particles.initial_color, dtype=np.float32)
    add_point_attribute(mesh, ATTRIBUTE_COLOR, "FLOAT_COLOR", np.tile(initial, (len(mesh.vertices), 1)))
    mesh.update()


def discard_active(ob: Any) -> None:
    """Start a controller empty. New births overwrite every field of a reused slot."""
    prop = ob.mw.particles
    if not prop.controller_present or not prop.num_active or not is_editable(ob):
        return
    mesh = ob.data
    if ATTRIBUTE_ACTIVE not in mesh.attributes or source_problem(mesh, ATTRIBUTE_ACTIVE):
        return
    mesh = _unique_mesh(ob)

    # In Blender 3.6 foreach_set can still write through to the original mesh
    # after duplication. Give the copy its own mask before clearing the slots.
    replace_point_attribute(mesh, ATTRIBUTE_ACTIVE, "BOOLEAN", np.zeros(len(mesh.vertices), dtype=bool))
    prop.num_active = prop.data_num_active = 0
    mesh.update()


class PointData(NamedTuple):
    field: str
    width: int
    dtype: Any


# The point-attribute types the particle code uses, each with its `foreach_get` field, values per point and NumPy type.
POINT_DATA_TYPES = {
    "BOOLEAN": PointData("value", 1, bool),
    "INT": PointData("value", 1, np.int32),
    "FLOAT": PointData("value", 1, np.float32),
    "FLOAT_VECTOR": PointData("vector", 3, np.float32),
    "FLOAT_COLOR": PointData("color", 4, np.float32),
}


def add_point_attribute(mesh: Any, name: str, data_type: str, values: Any) -> None:
    """Create one owned POINT attribute and copy `values` into it immediately."""
    field = POINT_DATA_TYPES[data_type].field
    attribute = mesh.attributes.new(name=name, type=data_type, domain="POINT")
    attribute.data.foreach_set(field, np.asarray(values).ravel())


def replace_point_attribute(mesh: Any, name: str, data_type: str, values: Any) -> None:
    """Like `add_point_attribute`, but first removes any attribute with the same name."""
    existing = mesh.attributes.get(name)
    if existing is not None:
        mesh.attributes.remove(existing)
    add_point_attribute(mesh, name, data_type, values)


def read_source_attribute(mesh: Any, name: str) -> Any:
    return read_point_attribute(mesh, name, SOURCE_TYPES[name])


def read_point_attribute(mesh: Any, name: str, data_type: str) -> Any:
    """Copy a POINT attribute of `data_type` into a new array, shaped (count, width) for vectors and colors.

    Raises `ValueError` when the mesh stores the attribute as another type.
    """
    attribute = mesh.attributes[name]
    if attribute.domain != "POINT":
        raise ValueError(f"{name} must be a vertex attribute")
    if attribute.data_type != data_type:
        raise ValueError(f"{name} must be a {data_type} attribute, not {attribute.data_type}")

    field, width, dtype = POINT_DATA_TYPES[data_type]
    values = np.empty(len(attribute.data) * width, dtype=dtype)
    attribute.data.foreach_get(field, values)
    return values.reshape(-1, width) if width != 1 else values


def read_pool(mesh: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read only source fields. Invalid attribute types can still be fingerprinted for recovery."""
    positions = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", positions.ravel())
    fields = {}
    for name, dtype in SOURCE_TYPES.items():
        field = mesh.attributes.get(name)
        if field is not None and field.domain == "POINT" and field.data_type == dtype:
            fields[name] = read_point_attribute(mesh, name, dtype)
    return positions, fields


def _slot_values(prop: Any, name: str, data_type: str, count: int) -> np.ndarray:
    """Fill new slots with birth defaults. Preserve unfamiliar point attributes with zero padding."""
    spec = POINT_DATA_TYPES[data_type]
    shape = (count, spec.width) if spec.width > 1 else (count,)
    if SOURCE_TYPES.get(name) != data_type:
        return np.zeros(shape, dtype=spec.dtype)
    if name == ATTRIBUTE_VERTEX_INDEX:
        return np.arange(count, dtype=spec.dtype)
    if name == ATTRIBUTE_SIZE:
        return np.ones(shape, dtype=spec.dtype)
    if name == ATTRIBUTE_COLOR:
        return np.full(shape, prop.initial_color, dtype=spec.dtype)
    if name == ATTRIBUTE_NORMAL:
        return np.full(shape, prop.initial_normal, dtype=spec.dtype)
    return np.zeros(shape, dtype=spec.dtype)


def add_source_attributes(mesh: Any, prop: Any, count: int) -> None:
    """Give new pools the same record fields as imported pools, including empty static records."""
    names = list(REQUIRED_ATTRIBUTES)
    if prop.controller_present:
        names.append(ATTRIBUTE_COLOR)  # A color modifier writes its keys here in game.

    for name in names:
        data_type = SOURCE_TYPES[name]
        if name == ATTRIBUTE_ACTIVE:
            values = active_mask(prop, count)
        else:
            values = _slot_values(prop, name, data_type, count)
        add_point_attribute(mesh, name, data_type, values)


def resize_pool(ob: Any, count: int) -> None:
    """Resize the mesh. The caller updates counts and the active mask after checking saved particles."""
    mesh = ob.data
    prop = ob.mw.particles
    kept = min(len(mesh.vertices), count)

    # Read and validate every field before clearing geometry. An unsupported
    # attribute must leave the artist's mesh intact.
    fields = []
    for attribute in mesh.attributes:
        name = attribute.name

        # The next refresh rewrites the derived preview attributes.
        if attribute.domain != "POINT" or name == "position" or name.startswith((".", PREVIEW_PREFIX)):
            continue

        data_type = attribute.data_type
        if data_type not in POINT_DATA_TYPES:
            raise ValueError(f"'{ob.name}' has point attribute '{name}' of type {data_type}, which cannot be resized")

        # Saved-particle retirement still needs a writable mask during the count update.
        values = _slot_values(prop, name, data_type, count)
        values[:kept] = read_point_attribute(mesh, name, data_type)[:kept]
        fields.append((name, data_type, values))

    positions = np.zeros((count, 3), dtype=np.float32)
    old_positions = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", old_positions.ravel())
    positions[:kept] = old_positions[:kept]
    uv_names = [layer.name for layer in mesh.uv_layers]

    # Clearing the geometry also removes every attribute and UV layer.
    mesh.clear_geometry()
    mesh.vertices.add(count)
    mesh.vertices.foreach_set("co", positions.ravel())

    for name, data_type, values in fields:
        add_point_attribute(mesh, name, data_type, values)
    for name in uv_names:
        mesh.uv_layers.new(name=name)
