"""Only Blender's evaluated frame changes advance the live clock. Paused edits reconcile displays."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import attributes, graph, initial, native, preview, simulation, snapshots, sprites

PREVIEW_ERRORS = (KeyError, ValueError, RuntimeError, np.linalg.LinAlgError)
SIMULATED_CONTROLLERS = {"NiParticleSystemController", "NiBSPArrayController"}


def _dependencies(source, entries, pool_anchor) -> tuple:
    """Objects and pose bones Blender must evaluate before the live update."""
    prop = source.mw.particles
    emitter = prop.emitter
    if emitter is None:
        raise ValueError(preview.missing_emitter_error(prop))

    targets = [(emitter, prop.emitter_bone)]
    for anchor in (pool_anchor, simulation.follow_anchor(emitter, include_self=True)):
        if anchor:
            targets.append((anchor, ""))
            if anchor.parent:
                targets.append((anchor.parent, native.parent_bone(anchor)))

    for entry in entries:
        targets.append((entry.bl_object, entry.bone))
        if entry.parent_object:
            targets.append((entry.parent_object, entry.parent_bone))

    # Bone Info requests pose evaluation. Object Info also tracks armature motion.
    targets.extend((target, "") for target, bone in tuple(targets) if bone)
    return tuple(dict.fromkeys(pair for pair in targets if pair[0] != source))


def _dependency_key(dependencies):
    return tuple((target.session_uid, bone) for target, bone in dependencies)


class _Failure(NamedTuple):
    source: Any
    scene_uid: int
    frame: int | None
    fingerprint: str | None


@dataclass
class _Runtime:
    sessions: dict[int, Session] = field(default_factory=dict)
    failures: dict[int, _Failure] = field(default_factory=dict)
    saving: list[native.Solver] = field(default_factory=list)
    suspended: bool = False
    preparing: bool = False
    scene_key: tuple[int, str, int] | None = None
    rendering: bool = False
    render_frame: int | None = None
    render_displaced: list[native.Solver] = field(default_factory=list)

    @property
    def defer_initial_tick(self) -> bool:
        # Frame preparation also guards against reentering prepare_frame during evaluation.
        return self.preparing or self.rendering


_runtime = _Runtime()


class Session:
    """Owns one temporary viewport display and the solver that fills it."""

    @classmethod
    def create(cls, solver: native.Solver) -> Session:
        source = solver.source
        entries = native.array_entries(source, solver.scene)
        anchor = simulation.follow_anchor(source)
        dependencies = _dependencies(source, entries, anchor)

        # Object Info suffices for visible rigs before Blender 5.1. Keep bone
        # names in the session key so changing bones still restarts playback.
        display_targets = dependencies
        if not preview.SUPPORTS_BONE_INFO:
            display_targets = tuple((target, "") for target, bone in dependencies if not bone)
        display = sprites.attach_live(
            source,
            "Morrowind Live Particles",
            preview.ensure_sprite_material(source),
            dependencies=display_targets,
            anchored=anchor is not None,
        )

        try:
            display.node_group[preview.PREVIEW_OWNER_KEY] = 1
            display.node_group[preview.LIVE_KEY] = True
            session = cls(solver, display, dependencies, entries, anchor)
        except Exception:
            # Construction can fail before a Session exists to detach the new display.
            preview.remove_live_tree(display.node_group)
            raise

        # Restoring a display after a save must show the last tick without
        # advancing the clock. A fresh solver needs an evaluated pose first.
        try:
            if solver.last_frame is not None:
                session.publish(solver)
            elif not _runtime.defer_initial_tick:
                # Don't latch an unevaluated pose from an excluded layer. If every
                # layer excludes the pool, wait for its first evaluated frame.
                layer = bpy.context.view_layer
                if layer is None or source.name not in layer.objects:
                    layer = next((v for v in solver.scene.view_layers if source.name in v.objects), None)
                if layer is not None:
                    layer.update()
                    session.advance(layer.depsgraph)
                    layer.update()
        except Exception:
            session.detach()
            raise
        return session

    def __init__(self, solver: native.Solver, display, dependencies, entries, anchor):
        self.solver = solver
        self.source = solver.source
        self.render_solver: native.Solver | None = None

        self.tree = display.node_group
        self.buffer = self.tree[sprites.BUFFER_KEY]
        self.mesh = self.buffer.data
        self.display_uid = display.persistent_uid

        self.dependency_key = _dependency_key(dependencies)
        self.entries = entries
        self.anchored = anchor is not None
        self.display_key = _display_key(self.source, anchor)
        self.material_key = _material_key(self.source)

        # Both solvers publish into the same fixed-capacity mesh.
        capacity = self.solver.capacity
        self.count = 0
        self.positions = np.zeros(capacity * 3, dtype=np.float32)
        self.sizes = np.zeros(capacity, dtype=np.float32)
        self.colors = np.zeros(capacity * 4, dtype=np.float32)
        self.active = np.zeros(capacity, dtype=bool)

    def usable(self, scene, anchor) -> bool:
        try:
            return (
                scene == self.solver.scene
                and self.display_key == _display_key(self.source, anchor)
                and self.tree.users > 0
                and self.buffer.data == self.mesh
                and any(modifier.type == "NODES" and modifier.node_group == self.tree for modifier in self.source.modifiers)
            )
        except ReferenceError:
            # A user can delete the temporary data from the Outliner.
            return False

    def sync_material(self) -> bool:
        # Enabling colors can create the first material while particles are in flight.
        key = _material_key(self.source)
        if self.material_key != key:
            node = next((node for node in self.tree.nodes if node.bl_idname == "GeometryNodeSetMaterial"), None)
            if node is None:
                return False
            node.inputs["Material"].default_value = preview.ensure_sprite_material(self.source)
            self.material_key = key
        return True

    def advance(self, depsgraph) -> None:
        rendering = depsgraph.mode == "RENDER"
        solver = self.solver
        if rendering:
            if self.render_solver is None:
                self.render_solver = native.Solver(self.solver.scene, self.source)
            solver = self.render_solver

        # Only the viewport has a matching prepare_frame pass. Render layers
        # discover their own sources on each output frame.
        if solver.advance(depsgraph, None if rendering else self.entries):
            self.publish(solver)

    def publish(self, solver: native.Solver) -> None:
        self.count = solver.simulation.write(self.positions, self.sizes, self.colors)
        self.sizes[: self.count] *= solver.radius
        self.active[: self.count] = True
        self.active[self.count :] = False

        world = solver.world if self.anchored else None
        sprites.write(self.mesh, self.positions, self.sizes, self.colors, self.active, world)

    def clear_render(self) -> None:
        # A bad pose or failed tick invalidates only the render solver.
        self.render_solver = None
        self.count = 0
        self.active.fill(False)
        sprites.write(self.mesh, self.positions, self.sizes, self.colors, self.active, None)

    def detach(self) -> None:
        # A deleted tree leaves an empty modifier. Its stack UID still identifies it.
        with suppress(ReferenceError):
            for modifier in self.source.modifiers:
                if (
                    modifier.type == "NODES"
                    and modifier.persistent_uid == self.display_uid
                    and (modifier.node_group is None or modifier.node_group == self.tree)
                ):
                    self.source.modifiers.remove(modifier)
                    break

        with suppress(ReferenceError):
            preview.remove_live_tree(self.tree)

        # A user can delete the node tree and leave its unlinked buffer behind.
        with suppress(ReferenceError):
            if not self.buffer.users:
                bpy.data.objects.remove(self.buffer)
        with suppress(ReferenceError):
            if not self.mesh.users:
                bpy.data.meshes.remove(self.mesh)


def _display_key(source, anchor):
    """Changes that require a new buffer or different sprite nodes."""
    return source.data.session_uid, len(source.data.vertices), anchor.session_uid if anchor else None


def _material_key(source):
    material = source.active_material
    return material.session_uid if material else None, attributes.ATTRIBUTE_COLOR in source.data.attributes


@persistent
def restore_history(*_args):
    preview.remove_orphaned_displays()
    ensure_scene(bpy.context.scene)


def _failure_stamp(source, scene, *, pose_dependent: bool) -> _Failure:
    # Retry a singular pose on the next frame, including bone and anchor motion.
    # A timeline jump alone cannot repair a malformed pool or an excessive warm-up.
    fingerprint = snapshots.input_fingerprint(source, scene=scene) if source.mw.particles.emitter else None
    frame = scene.frame_current if pose_dependent else None
    return _Failure(source, scene.session_uid, frame, fingerprint)


def _failed(source, scene, error):
    if running(source):
        stop(source)
    source.mw.particles.preview_problem = str(error)
    pose_dependent = isinstance(error, np.linalg.LinAlgError)
    _runtime.failures[source.session_uid] = _failure_stamp(source, scene, pose_dependent=pose_dependent)


def session_for(source) -> Session | None:
    return _runtime.sessions.get(source.session_uid) if native.SUPPORTED else None


def running(source) -> bool:
    return session_for(source) is not None


def anchored_world(source):
    """The viewport sample stays valid between bursts, even when the mesh is empty."""
    if (session := session_for(source)) and session.anchored:
        return session.solver.world
    return None


def _can_simulate(prop) -> bool:
    return native.SUPPORTED and prop.controller_present and prop.controller_type in SIMULATED_CONTROLLERS


def requested(source) -> bool:
    return (
        _can_simulate(source.mw.particles)
        and source.is_editable
        and source.mw.particles.enabled
        and bool(source.data.vertices)
        and not preview.is_baked(source)
    )


def stop(source) -> None:
    if graph.is_editable(source) and not preview.is_baked(source):
        _detach(source)


def _detach(source) -> None:
    if native.SUPPORTED:
        _runtime.failures.pop(source.session_uid, None)
        if session := _runtime.sessions.pop(source.session_uid, None):
            session.detach()
            return
    preview.remove_owned(source)


@persistent
def stop_all(*_args):
    _runtime.scene_key = None
    _runtime.rendering = False
    _runtime.render_frame = None
    _runtime.saving.clear()
    _runtime.render_displaced.clear()
    _runtime.failures.clear()
    while _runtime.sessions:
        _, session = _runtime.sessions.popitem()
        session.detach()


# Saving should neither serialize the transient mesh nor interrupt a live trail.
# Keep only the solver while Blender writes the file, then restore its display.
@persistent
def before_save(*_args):
    while _runtime.sessions:
        _, session = _runtime.sessions.popitem()
        session.detach()
        _runtime.saving.append(session.solver)


def _restore_displays(solvers):
    while solvers:
        solver = solvers.pop()
        source = solver.source
        try:
            if source.mode == "OBJECT" and requested(source) and solver.capacity == len(source.data.vertices):
                _runtime.sessions[source.session_uid] = Session.create(solver)
        except ReferenceError:
            continue  # The pool was removed since its last tick.
        except PREVIEW_ERRORS as error:
            _failed(source, solver.scene, error)


@persistent
def after_save(*_args):
    _restore_displays(_runtime.saving)
    ensure_scene(bpy.context.scene)


def _retain_live(source, scene) -> bool:
    session = session_for(source)
    anchor = simulation.follow_anchor(source)
    if session is None or not session.usable(scene, anchor):
        return False

    # Resolve the hierarchy once, then sample those entries after pose evaluation.
    entries = native.array_entries(source, scene)
    dependencies = _dependencies(source, entries, anchor)
    if session.dependency_key != _dependency_key(dependencies) or not session.sync_material():
        return False

    session.entries = entries
    return True


def _refresh_live(source, *, restart: bool) -> bool:
    scene = bpy.context.scene
    uid = source.session_uid
    failed = _runtime.failures.get(uid)

    # A bad viewport pose says nothing about the first pose of a render.
    if failed and not restart and not _runtime.rendering:
        if failed == _failure_stamp(source, scene, pose_dependent=failed.frame is not None):
            return False

    try:
        if not restart and _retain_live(source, scene):
            return True

        # Links, muting and emitter transforms can change before the depsgraph
        # notification that retires a NIF's saved particles. Seed from the final pool.
        initial.check_edit(source)
        _detach(source)
        if len(source.data.vertices) > 65535:
            raise ValueError("Choose an unbaked pool with 1 to 65535 slots")
        _runtime.sessions[uid] = Session.create(native.Solver(scene, source))
    except PREVIEW_ERRORS as error:
        _failed(source, scene, error)
        return False

    if source.mw.particles.preview_problem:
        source.mw.particles.preview_problem = ""
    return True


def _refresh_static(source, *, restart: bool) -> bool:
    prop = source.mw.particles

    # Live and static displays share an ownership tag. Only a static display
    # carries these inputs, so a paused switch from live always rebuilds it.
    if not restart:
        modifier = preview.owned_modifier(source)
        if modifier and modifier.node_group.get(preview.STATIC_INPUTS_KEY) == preview.static_inputs(source):
            return True

    _detach(source)

    try:
        preview.attach_static(source)
    except PREVIEW_ERRORS as error:
        prop.preview_problem = str(error)
        return False

    prop.preview_problem = ""
    if prop.controller_present:
        reason = "Controller without a native extension" if not native.SUPPORTED else f"Controller '{prop.controller_type}'"
        prop.preview_problem = f"{reason} {preview.SOURCE_ONLY_WARNING}"
    return True


def refresh(source, *, restart: bool = False, discard_bake: bool = False) -> bool:
    """Keep a usable display during automatic updates. Explicit restarts retry even unchanged inputs."""
    if not graph.is_editable(source) or (not discard_bake and preview.is_baked(source)):
        return False

    prop = source.mw.particles
    if not preview.SUPPORTED:
        prop.preview_problem = preview.VERSION_WARNING
        return False
    if source.type != "MESH" or not prop.enabled:
        prop.preview_problem = "The active object is not a retained particle mesh"
        return False

    # Resizing to zero leaves a valid pool with nothing to draw.
    if not source.data.vertices:
        _detach(source)
        if prop.preview_problem:
            prop.preview_problem = ""
        return True

    if _can_simulate(prop):
        if source.mode != "OBJECT":
            prop.preview_problem = "Choose an editable Morrowind particle controller in Object Mode"
            return False
        return _refresh_live(source, restart=restart)
    return _refresh_static(source, restart=restart)


@contextmanager
def suspend_playback():
    """Keep temporary import frames out of the clocks of existing particle systems."""
    previous = _runtime.suspended
    _runtime.suspended = True
    try:
        yield
    finally:
        _runtime.suspended = previous


# Reconcile object and graph changes before evaluation. A new display needs
# dependency links in place before Blender samples a hidden emitter.
@persistent
def scene_updated(scene, depsgraph):
    if depsgraph.id_type_updated("SCENE") or depsgraph.id_type_updated("COLLECTION"):
        _runtime.scene_key = None


def _retry_failures(scene):
    # A failed pool has no session. Keep checking just that source until repaired.
    for uid, failure in list(_runtime.failures.items()):
        source = failure.source
        try:
            name = source.name
        except ReferenceError:
            del _runtime.failures[uid]
            continue
        if failure.scene_uid != scene.session_uid or scene.objects.get(name) != source:
            continue
        if source.mode == "OBJECT" and source.is_editable and source.mw.particles.enabled:
            refresh(source)


@persistent
def prepare_frame(scene, *_args):
    if _runtime.suspended or _runtime.preparing or _runtime.rendering or scene != bpy.context.scene:
        return

    _runtime.preparing = True
    try:
        # A direct collection link can precede the next depsgraph notification.
        # Count scene members, excluding our unlinked display buffers.
        key = (scene.session_uid, bpy.context.mode, len(scene.objects))
        if key != _runtime.scene_key:
            ensure_scene(scene)
            _runtime.scene_key = key
            return

        for session in list(_runtime.sessions.values()):
            try:
                if session.solver.scene != scene or session.source.mode != "OBJECT":
                    continue

                # A duplicate inherited the original display.
                rescan = session.tree.users > 1
            except ReferenceError:
                # The source or its temporary tree disappeared in the Outliner.
                rescan = True

            if rescan:
                ensure_scene(scene)
                return
            refresh(session.source)

        _retry_failures(scene)
    finally:
        _runtime.preparing = False


@persistent
def on_frame(scene, depsgraph):
    if _runtime.suspended or not _runtime.sessions or depsgraph is None:
        return

    rendering = depsgraph.mode == "RENDER"
    if rendering:
        # Cycles may visit neighbouring frames for motion vectors and blur.
        if scene.frame_current != _runtime.render_frame:
            return
    elif _runtime.rendering:
        return

    for uid, session in list(_runtime.sessions.items()):
        source = session.source
        try:
            # An excluded layer can arrive first with the previous pose. Let
            # the first layer that actually evaluates this pool consume the tick.
            if scene != session.solver.scene or source.name not in depsgraph.view_layer.objects:
                continue

            if not rendering and (source.mode != "OBJECT" or not requested(source)):
                stop(source)
                _runtime.scene_key = None
                continue

            session.advance(depsgraph)
        except ReferenceError:
            _runtime.sessions.pop(uid, None)
            session.detach()
        except PREVIEW_ERRORS as error:
            if rendering:
                session.clear_render()
                print(f"Particle render skipped '{source.name}' at frame {scene.frame_current}: {error}")
            else:
                _failed(source, scene, error)


@persistent
def ensure_scene(scene, *_args):
    context = bpy.context
    if scene is None:
        return
    if scene != context.scene:
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            ensure_scene(scene)
        return

    for source in list(scene.objects):
        if (
            source.type == "MESH"
            and source.mode == "OBJECT"
            and source.is_editable
            and source.is_property_set("mw")
            and source.mw.particles.enabled
        ):
            refresh(source)


def _can_update_render(scene):
    return bpy.app.background or scene.render.use_lock_interface


@persistent
def render_init(scene, *_args):
    # Background renders do not set is_job_running("RENDER"). Give each render
    # its own clock, leaving the viewport's in-flight particles untouched.
    _runtime.rendering = True

    # An unlocked viewport can read the same mesh concurrently with an
    # interactive render job. In that case keep its current particle geometry.
    if _can_update_render(scene):
        # Scenes sharing an object share one modifier stack. Keep the viewport
        # solver while the render scene attaches its own emitter dependencies.
        for session in list(_runtime.sessions.values()):
            try:
                if session.solver.scene == scene or scene.objects.get(session.source.name) != session.source:
                    continue
            except ReferenceError:
                continue  # The object or its scene was deleted before the next viewport tick.

            _runtime.render_displaced.append(session.solver)
            stop(session.source)

        ensure_scene(scene)


@persistent
def render_pre(scene, *_args):
    if _can_update_render(scene):
        _runtime.render_frame = scene.frame_current


@persistent
def render_end(scene, *_args):
    _runtime.rendering = False

    for solver in _runtime.render_displaced:
        with suppress(ReferenceError):
            stop(solver.source)
    _restore_displays(_runtime.render_displaced)

    # Cancellation can happen before render_pre. Displaced sessions still
    # needed restoring, but no render frame has overwritten the viewport mesh.
    if _runtime.render_frame is None:
        return

    _runtime.render_frame = None
    for uid, session in list(_runtime.sessions.items()):
        session.render_solver = None
        try:
            if session.solver.scene == scene and session.solver.last_frame is not None:
                session.publish(session.solver)
        except ReferenceError:
            _runtime.sessions.pop(uid, None)
            session.detach()


class RestartPreview(bpy.types.Operator):
    """Start from the saved pool at the current emitter pose"""

    bl_idname = "object.mw_particle_restart"
    bl_label = "Restart Live Particles"

    @classmethod
    def poll(cls, context):
        source = graph.particle_object(context)
        return source is not None and context.mode == "OBJECT" and requested(source)

    def execute(self, context):
        source = cast(Any, context.active_object)  # poll checked the pool. Blender registers Object.mw dynamically.
        if not refresh(source, restart=True):
            self.report({"WARNING"}, source.mw.particles.preview_problem)
            return {"CANCELLED"}
        return {"FINISHED"}


_handlers = (
    (bpy.app.handlers.depsgraph_update_post, scene_updated),
    (bpy.app.handlers.frame_change_pre, prepare_frame),
    (bpy.app.handlers.frame_change_post, on_frame),
    (bpy.app.handlers.animation_playback_pre, ensure_scene),
    (bpy.app.handlers.render_init, render_init),
    (bpy.app.handlers.render_pre, render_pre),
    (bpy.app.handlers.render_complete, render_end),
    (bpy.app.handlers.render_cancel, render_end),
    (bpy.app.handlers.save_post, after_save),
    (bpy.app.handlers.save_post_fail, after_save),
    (bpy.app.handlers.undo_pre, stop_all),
    (bpy.app.handlers.redo_pre, stop_all),
    (bpy.app.handlers.load_pre, stop_all),
    (bpy.app.handlers.save_pre, before_save),
    (bpy.app.handlers.undo_post, restore_history),
    (bpy.app.handlers.redo_post, restore_history),
    (bpy.app.handlers.load_post, restore_history),
)


def register():
    bpy.utils.register_class(RestartPreview)
    for handlers, handler in _handlers:
        if handler not in handlers:
            handlers.append(handler)


def unregister():
    stop_all()
    for handlers, handler in _handlers:
        if handler in handlers:
            handlers.remove(handler)
    bpy.utils.unregister_class(RestartPreview)
