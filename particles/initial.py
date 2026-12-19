"""The particles already alive in a NIF belong to the simulation that created them."""

from dataclasses import dataclass
from typing import Any, cast

import bpy
from bpy.app.handlers import persistent

from . import attributes, emitters, snapshots


@dataclass(slots=True)
class _Watch:
    source: bpy.types.Object
    settings: dict | None


# Only pools that still have imported particles need watching. Never store
# another copy of the particles or depend on an installed preview modifier.
_saved: dict[int, _Watch] = {}
_IGNORED = frozenset({"initial_size", "particle_radius", "initial_normal", "name", "num_active", "data_num_active"})


def _settings(ob):
    prop = ob.mw.particles

    # Loading a file and undoing rebuild watches for every scene, including inactive ones.
    scene = next(iter(ob.users_scene), None)
    snapshot = snapshots.particle_settings(prop, scene=scene, exclude_animated=True, exclude=_IGNORED)
    if snapshot.graph_error is not None:
        return None  # Wait until the artist finishes reconnecting the graph.

    # Renaming an emitter doesn't change births. Its authored transform does,
    # but evaluating a different frame of a keyed transform doesn't.
    settings = snapshot.values
    emitter = prop.emitter
    if emitter:
        settings["emitter"] = emitter.as_pointer()
        settings["transform"] = emitters.local_transform_signature(emitter, prop.emitter_bone)
    return settings


def watch(ob):
    prop = ob.mw.particles
    if (
        prop.enabled
        and prop.controller_present
        and prop.num_active
        and not prop.import_problem
        and attributes.is_editable(ob)
    ):
        _saved[ob.as_pointer()] = _Watch(ob, _settings(ob))


def discard_active(ob):
    attributes.discard_active(ob)
    if not ob.mw.particles.num_active:
        _saved.pop(ob.as_pointer(), None)


def check_edit(ob):
    watch = _saved.get(ob.as_pointer())
    if watch is None:
        return
    settings = _settings(ob)
    if settings is None:
        return
    if watch.settings is None:
        watch.settings = settings
    elif settings != watch.settings:
        discard_active(ob)


def property_changed(owner):
    # Capture property edits in the same undo step, even without an active preview.
    if not _saved or owner.is_evaluated:
        return
    if isinstance(owner, bpy.types.Object):
        check_edit(owner)
    else:
        _check_owners({owner})


def _check_owners(changed):
    for key, watch in list(_saved.items()):
        ob = watch.source
        try:
            mw = cast(Any, ob).mw  # The add-on registers Object.mw at runtime.
        except ReferenceError:  # The object was deleted.
            del _saved[key]
            continue
        if ob in changed or mw.particle_tree in changed or mw.particles.emitter in changed:
            check_edit(ob)


@persistent
def _updated(scene, depsgraph):
    # Blender owns emitter transforms, link edits and node muting.
    if not _saved:
        return

    changed = {update.id.original for update in depsgraph.updates}
    _check_owners(changed)

    # Duplicate reports the new object before its first edit, while it still shares
    # the source tree. A new import has a separate tree and no resolved emitter yet.
    for ob in changed:
        if not isinstance(ob, bpy.types.Object) or ob.type != "MESH" or ob.as_pointer() in _saved:
            continue
        if not ob.is_property_set("mw"):
            continue
        tree = cast(Any, ob).mw.particle_tree
        if tree and any(cast(Any, entry.source).mw.particle_tree == tree for entry in _saved.values()):
            watch(ob)


@persistent
def _clear(*_args):
    _saved.clear()


@persistent
def _reset(*_args):
    _saved.clear()
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.is_property_set("mw"):
            watch(ob)


_handlers = (
    (bpy.app.handlers.depsgraph_update_post, _updated),
    (bpy.app.handlers.load_pre, _clear),
    (bpy.app.handlers.undo_pre, _clear),
    (bpy.app.handlers.redo_pre, _clear),
    (bpy.app.handlers.load_post, _reset),
    (bpy.app.handlers.undo_post, _reset),
    (bpy.app.handlers.redo_post, _reset),
)


def register():
    for handlers, handler in _handlers:
        if handler not in handlers:
            handlers.append(handler)


def unregister():
    for handlers, handler in _handlers:
        if handler in handlers:
            handlers.remove(handler)
    _saved.clear()
