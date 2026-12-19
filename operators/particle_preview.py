from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix

from ..particles import graph, native, preview, runtime


CAMERA_NAME = "MW Particle Preview Camera"
CAMERA_OWNER_KEY = "mw_particle_preview_camera"


@dataclass
class _ViewSession:
    # Names, unlike Blender references, survive undo and a deleted camera. Blender 3.6 has no session UIDs.
    scene_name: str
    previous_camera_name: str | None
    use_local_camera: bool
    lock_camera: bool
    perspective: Literal["PERSP", "ORTHO", "CAMERA"]
    camera_zoom: float
    camera_offset: tuple[float, float]
    last_view: tuple | None = None


# Keyed by the 3D View space's pointer. Loading a file clears it, because the loaded spaces are new.
_sessions: dict[int, _ViewSession] = {}

# Blender restores the scene camera on undo. Retain the viewport settings for redo
# when Add Particle Effect started the preview. Manual camera toggles have no undo step.
_automatic: dict[int, _ViewSession] = {}


def clear_sessions():
    _sessions.clear()
    _automatic.clear()
    if bpy.app.timers.is_registered(follow_view):
        bpy.app.timers.unregister(follow_view)


@persistent
def load_post(*_args):
    clear_sessions()


def view3d_space(context):
    """The space of the context's 3D View, or else of the screen's first one, or None.

    Only a 3D View with a main region counts.
    """
    areas = [context.area] if context.area is not None else []
    if context.screen is not None:
        areas.extend(context.screen.areas)
    for area in areas:
        space = area.spaces.active
        if isinstance(space, bpy.types.SpaceView3D) and any(region.type == "WINDOW" for region in area.regions):
            return space
    return None


class ParticlePreviewRefresh(bpy.types.Operator):
    """Rebuild the particle display from the saved pool"""

    bl_idname = "object.mw_particle_preview_refresh"
    bl_label = "Refresh Particle Preview"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (source := graph.editable_particle(context)) is not None and not preview.is_baked(source)

    def execute(self, context):
        if runtime.refresh(context.active_object, restart=True):
            return {"FINISHED"}
        self.report({"WARNING"}, context.active_object.mw.particles.preview_problem)
        return {"CANCELLED"}


class ParticlePreviewSwitchLive(bpy.types.Operator):
    """Remove this pool's packed particle preview and start from its saved particles"""

    bl_idname = "object.mw_particle_switch_live"
    bl_label = "Switch to Live"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        source = graph.particle_object(context)
        return (
            native.SUPPORTED and source is not None and source.is_editable
            and source.mode == "OBJECT" and preview.is_baked(source)
        )

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title="Remove this pool's packed particle preview?", confirm_text=self.bl_label,
        )

    def execute(self, context):
        source = graph.particle_object(context)
        if not runtime.refresh(source, restart=True, discard_bake=True):
            self.report({"WARNING"}, source.mw.particles.preview_problem)
        return {"FINISHED"}


def _match_view(camera, space):
    region = space.region_3d
    # Place the camera at the perspective eye, `view_distance` behind the pivot, in both modes. An
    # ortho view matrix puts its eye on the pivot, which would clip everything behind it and shift
    # the pivot on leave.
    rotation = region.view_rotation.to_matrix().to_4x4()
    eye = Matrix.Translation((0.0, 0.0, region.view_distance))
    camera.matrix_world = Matrix.Translation(region.view_location) @ rotation @ eye

    # is_perspective can still describe the previous projection until the next redraw.
    projection = region.view_perspective
    if projection == "CAMERA":
        projection = "PERSP" if region.is_perspective else "ORTHO"
    if camera.data.type != projection:
        camera.data.type = projection
    if camera.data.lens != space.lens:
        camera.data.lens = space.lens
    if projection == "ORTHO":
        camera.data.ortho_scale = region.view_distance * camera.data.sensor_width / space.lens


def _is_preview_camera(camera):
    return camera is not None and camera.type == "CAMERA" and camera.get(CAMERA_OWNER_KEY)


def follow_view():
    """Keep billboards facing the viewport during free navigation."""
    if not _sessions:
        return None
    wm = bpy.context.window_manager
    if wm.is_interface_locked or bpy.app.is_job_running("RENDER"):
        return 0.25

    following = False
    for window in wm.windows:
        scene = window.scene
        camera = scene.camera
        if not _is_preview_camera(camera):
            continue
        for area in window.screen.areas:
            space = area.spaces.active
            session = _sessions.get(space.as_pointer())
            if session is None or session.scene_name != scene.name or space.type != "VIEW_3D":
                continue
            region = space.region_3d
            if region.view_perspective == "CAMERA" or space.use_local_camera:
                # Blender handles navigation while locked to the camera.
                session.last_view = None
                continue

            following = True
            view = (
                tuple(region.view_rotation), tuple(region.view_location), region.view_distance,
                region.view_perspective, space.lens,
            )
            if view != session.last_view:
                _match_view(camera, space)
                session.last_view = view

    # Area type changes retire the old space. Keep inactive workspaces
    # available for Leave, but poll them slowly until a window shows them.
    visible = {area.spaces.active.as_pointer() for window in wm.windows for area in window.screen.areas}
    if not _sessions.keys() <= visible:
        views = {area.spaces.active.as_pointer() for screen in bpy.data.screens for area in screen.areas
                 if area.type == "VIEW_3D"}
        for key in _sessions.keys() - views:
            del _sessions[key]
            _automatic.pop(key, None)
    if not _sessions:
        return None

    # Blender runs timers after navigation events and before drawing. A fixed
    # interval here lets an orbit draw frames with the previous sprite rotation.
    if following:
        return 0.0
    return 1 / 30 if visible.intersection(_sessions) else 0.5


def start_camera_for_add(context):
    # Adding from a script or another editor must not take over an unrelated viewport.
    space = context.space_data
    if not isinstance(space, bpy.types.SpaceView3D) or space.region_3d is None:
        return

    scene = context.scene
    key = space.as_pointer()
    if _is_preview_camera(scene.camera) and any(session.scene_name == scene.name for session in _sessions.values()):
        return

    # If the preview camera was deleted, keep the original camera for Leave.
    session = _sessions.get(key)
    if session is not None and (session.scene_name != scene.name or scene.camera is not None):
        _restore_view(space, _sessions.pop(key))

    _enter_camera(scene, space)
    _automatic[key] = _sessions[key]


def _enter_camera(scene, space):
    region_3d = space.region_3d
    key = space.as_pointer()
    if key not in _sessions:
        _sessions[key] = _ViewSession(
            scene_name=scene.name,
            previous_camera_name=scene.camera.name if scene.camera else None,
            use_local_camera=space.use_local_camera,
            lock_camera=space.lock_camera,
            perspective=region_3d.view_perspective,
            camera_zoom=region_3d.view_camera_zoom,
            camera_offset=tuple(region_3d.view_camera_offset),
        )

    camera = next((ob for ob in scene.objects if _is_preview_camera(ob)), None)
    if camera is None:
        camera = bpy.data.objects.new(CAMERA_NAME, bpy.data.cameras.new(CAMERA_NAME))
        camera[CAMERA_OWNER_KEY] = 1
        camera.hide_render = True
        scene.collection.objects.link(camera)

    # The scene camera still drives billboards while hidden. Otherwise its
    # frame and up marker sit over the effect during free navigation.
    camera.hide_viewport = True
    camera.data.sensor_fit = "AUTO"
    camera.data.sensor_width = 36.0
    camera.data.shift_x = camera.data.shift_y = 0.0
    camera.data.show_passepartout = False  # Blender 3.6 has no overlay toggle for this, only the camera flag.
    camera.data.clip_start = space.clip_start
    camera.data.clip_end = space.clip_end
    _match_view(camera, space)

    scene.camera = camera
    _activate_view(space, _sessions[key])


def _activate_view(space, session):
    space.use_local_camera = False
    session.last_view = None
    if not bpy.app.timers.is_registered(follow_view):
        bpy.app.timers.register(follow_view)

    # Blender skips Auto Perspective in locked camera view. Follow an orthographic
    # view freely, including on redo if the user has since orbited into perspective.
    region_3d = space.region_3d
    if region_3d.view_perspective == "ORTHO" or session.perspective == "ORTHO":
        return

    region_3d.view_perspective = "CAMERA"
    space.lock_camera = True

    # Blender doubles a free view's viewplane with CAMERA_PARAM_ZOOM_INIT_PERSP, and camera zoom 0
    # applies the same factor in camera view, so the two views match exactly.
    region_3d.view_camera_zoom = 0.0
    region_3d.view_camera_offset = (0.0, 0.0)


def _restore_view(space, session):
    region_3d = space.region_3d
    space.use_local_camera = session.use_local_camera
    space.lock_camera = session.lock_camera
    region_3d.view_camera_zoom = session.camera_zoom
    region_3d.view_camera_offset = session.camera_offset
    if region_3d.view_perspective == "CAMERA":
        region_3d.view_perspective = session.perspective


@persistent
def camera_history_post(*_args):
    if not _automatic:
        return
    for window in bpy.context.window_manager.windows:
        scene = window.scene
        in_preview = _is_preview_camera(scene.camera)
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            key = space.as_pointer()
            session = _automatic.get(key)
            if session is None or session.scene_name != scene.name:
                continue
            if in_preview and key not in _sessions:
                _sessions[key] = session
                _activate_view(space, session)
            elif not in_preview and key in _sessions:
                del _sessions[key]
                _restore_view(space, session)
    if not _sessions and bpy.app.timers.is_registered(follow_view):
        bpy.app.timers.unregister(follow_view)


class ParticlePreviewCameraEnter(bpy.types.Operator):
    """Face particle sprites toward this view, including when switching to front, side or top views"""

    bl_idname = "view3d.mw_particle_preview_enter"
    bl_label = "Enter Particle Preview Camera"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return view3d_space(context) is not None

    def execute(self, context):
        space = view3d_space(context)
        assert space is not None  # poll
        _automatic.pop(space.as_pointer(), None)
        _enter_camera(context.scene, space)
        return {"FINISHED"}


class ParticlePreviewCameraLeave(bpy.types.Operator):
    """Restore the previous scene camera and keep the current viewing angle"""

    bl_idname = "view3d.mw_particle_preview_leave"
    bl_label = "Leave Particle Preview Camera"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        space = view3d_space(context)
        return space is not None and space.as_pointer() in _sessions

    def execute(self, context):
        space = view3d_space(context)
        assert space is not None  # poll
        _automatic.pop(space.as_pointer(), None)
        session = _sessions.pop(space.as_pointer())
        if not _sessions:
            clear_sessions()
        region_3d = space.region_3d
        assert region_3d is not None  # poll found a main region
        in_camera = region_3d.view_perspective == "CAMERA"

        # Navigation in preview moves the locked camera, so leave from where it ended up. The
        # `view_matrix` setter reads a perspective eye, and entry put the camera at one in both modes.
        camera = context.scene.camera
        view_matrix = None
        if in_camera and _is_preview_camera(camera):
            view_matrix = camera.matrix_world.inverted()

        if session.scene_name == context.scene.name:
            name = session.previous_camera_name
            previous = bpy.data.objects.get(name) if name else None
            # A deleted previous camera leaves the preview camera active.
            if name is None or previous is not None:
                context.scene.camera = previous
        _restore_view(space, session)
        if view_matrix is not None:
            region_3d.view_matrix = view_matrix
        return {"FINISHED"}
