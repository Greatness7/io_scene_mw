"""Blender controls that edit individual bits of a retained NIF flags value."""

import bpy


def flag_bit(mask, name, description, forced=None, *, field="object_flags", default=False):
    """A checkbox view of one bit. `forced(self)` true means export sets the bit regardless."""

    def get(self):
        return (getattr(self, field) & mask) != 0 or (forced is not None and forced(self))

    def set_(self, value):
        flags = getattr(self, field)
        setattr(self, field, (flags | mask) if value else (flags & ~mask))

    return bpy.props.BoolProperty(name=name, description=description, default=default, get=get, set=set_, options=set())


def flag_field(mask, shift, name, description, items, *, field="object_flags", aliases=None):
    """A dropdown view of a multi-bit field. Keep equivalent encodings until the mode changes."""

    def get(self):
        value = (getattr(self, field) & mask) >> shift
        return aliases.get(value, value) if aliases else value

    def set_(self, value):
        if value != get(self):
            setattr(self, field, (getattr(self, field) & ~mask) | (value << shift))

    return bpy.props.EnumProperty(name=name, description=description, items=items, get=get, set=set_, options=set())
