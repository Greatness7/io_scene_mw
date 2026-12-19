"""Playback and frame scrubbing in the particle editor's 3D View."""

import blf
import bpy
from mathutils import Vector

from . import editor, graph
from .overlay import CIRCLE, Canvas, alpha_blend


class Timeline:
    """Use the same region pixels for drawing, picking and scrubbing."""

    def __init__(self, context):
        scene = context.scene
        if scene.use_preview_range:
            self.first, self.last = scene.frame_preview_start, scene.frame_preview_end
        else:
            self.first, self.last = scene.frame_start, scene.frame_end

        # The WINDOW region already excludes docked panels. Overlapping panels
        # leave the space below their controls available to viewport gizmos.
        scale = self.scale = context.preferences.system.ui_scale or 1.0
        width = min(640 * scale, context.region.width - 32 * scale)
        self.visible = width >= 160 * scale and context.region.height >= 100 * scale
        self.x = round((context.region.width - width) / 2)
        self.y = round(62 * scale)
        self.end = self.x + width
        self.play_end = self.x + 36 * scale
        self.half_height = 17 * scale

        self.digits = max(len(str(self.first)), len(str(self.last)))
        margin = (11 + 4 * self.digits) * scale
        self.start = self.play_end + margin
        self.stop = self.end - margin
        self.visible = self.visible and self.stop > self.start

    def pick(self, x, y):
        if not self.visible or abs(y - self.y) > self.half_height or not self.x <= x <= self.end:
            return None
        return "PLAY" if x < self.play_end else "SCRUB"

    def frame_at(self, x):
        if self.stop <= self.start or self.last <= self.first:
            return self.first
        t = min(1, max(0, (x - self.start) / (self.stop - self.start)))
        return self.first + round(t * (self.last - self.first))

    def position(self, frame):
        t = (frame - self.first) / max(1, self.last - self.first)
        return self.start + min(1, max(0, t)) * (self.stop - self.start)

    def ticks(self):
        # Keep labels legible from short loops to long scene ranges.
        yield self.first, True
        span = self.last - self.first
        if span <= 0 or self.stop <= self.start:
            return

        # Round the minimum label spacing up to 1, 2 or 5 times a power of ten.
        spacing = max(48, 10 * self.digits) * self.scale
        frames_per_label = span * spacing / (self.stop - self.start)
        step = 1
        while step * 10 < frames_per_label:
            step *= 10
        step *= next(n for n in (1, 2, 5, 10) if step * n >= frames_per_label)

        minor = max(1, step // (5 if step % 5 == 0 else 2))
        for frame in range(self.first + minor, self.last, minor):
            major = (frame - self.first) % step == 0 and self.stop - self.position(frame) >= spacing * 0.75
            yield frame, major
        yield self.last, True

    def draw(self, context, hover):
        if not self.visible:
            return

        canvas = Canvas(context)
        theme = context.preferences.themes[0].user_interface
        panel, button = theme.wcol_tooltip, theme.wcol_tool
        scale, x, y = self.scale, self.x, self.y
        playing = context.screen.is_animation_playing
        frame = context.scene.frame_current
        head = self.position(frame)
        accent = button.inner_sel

        blf.size(0, 12 * scale)
        labels = []

        def label(text, center, height, color):
            left = center - blf.dimensions(0, text)[0] / 2
            bottom = height - blf.dimensions(0, "H")[1] / 2
            labels.append((text, round(left), round(bottom), color))

        def box(left, right, center, half_height, style, color):
            # Blender exposes corner roundness as a fraction of half a UI unit.
            radius = min(10 * scale * style.roundness, half_height)
            bottom, top = center - half_height, center + half_height
            corners = (
                (right - radius, top - radius),
                (left + radius, top - radius),
                (left + radius, bottom + radius),
                (right - radius, bottom + radius),
            )
            quarter = len(CIRCLE) // 4
            points = [
                Vector(origin) + radius * CIRCLE[(i * quarter + round(quarter * j / 4)) % len(CIRCLE)]
                for i, origin in enumerate(corners)
                for j in range(5)
            ]
            canvas.fill(points, color)

        with alpha_blend():
            box(x, self.end, y, self.half_height, panel, panel.inner)

            color = list(button.inner)
            if hover == "PLAY":
                color[:3] = [min(1, c + 0.08) for c in color[:3]]
            box(x + 4 * scale, self.play_end - 4 * scale, y, self.half_height - 4 * scale, button, color)

            icon = (*button.text, 1)
            if playing:
                for bar in (15, 21):
                    p = x + bar * scale
                    canvas.stroke((p, y - 4 * scale), (p, y + 4 * scale), 1.4, icon)
            else:
                canvas.stroke((x + 14 * scale, y), (x + 23 * scale, y), 5.5, icon, arrowhead=True)

            base = y - 10 * scale
            canvas.stroke((self.start, base), (self.stop, base), 1, button.inner)
            canvas.stroke((self.start, base), (head, base), 1, accent)

            # Leave the current frame readable when it passes over a tick label.
            half = blf.dimensions(0, str(frame))[0] / 2 + 6 * scale
            for tick, major in self.ticks():
                p = self.position(tick)
                tint = (*panel.text, 0.8 if major else 0.4)
                tick_height = (5 if major else 2) * scale
                canvas.stroke((p, base), (p, base + tick_height), 0.6, tint)
                if not major:
                    continue

                clearance = half + blf.dimensions(0, str(tick))[0] / 2 + 2 * scale
                if abs(p - head) > clearance:
                    label(str(tick), p, y + 5 * scale, panel.text)

            box(head - half, head + half, y + 5 * scale, 9 * scale, button, accent)
            canvas.stroke((head, base), (head, y), 1, accent)
            canvas.dot((head, base), 4 if hover == "SCRUB" else 3, accent)
            label(str(frame), head, y + 5 * scale, button.text_sel)

            # BLF resets alpha blending, so finish the antialiased strokes first.
            for text, left, bottom, tint in labels:
                blf.position(0, left, bottom, 0)
                blf.color(0, *tint, 1)
                blf.draw(0, text)


class ToggleParticlePlayback(bpy.types.Operator):
    """Play or pause animation while the particle editor is open"""

    bl_idname = "screen.mw_particle_playback"
    bl_label = "Toggle Particle Playback"

    @classmethod
    def poll(cls, context):
        if not context.area or context.mode != "OBJECT" or context.screen.is_scrubbing:
            return False
        area = context.area
        if area.type == "VIEW_3D":
            area = editor.editor_area(context.screen)
        if not area or area.ui_type != graph.TREE:
            return False
        ob = graph.particle_object(context)
        return ob is not None and editor.shows_tree(area.spaces.active, ob)

    def execute(self, context):
        # animation_play toggles playback, including before Blender 5.2 added animation_pause.
        return bpy.ops.screen.animation_play()


class ParticleTimeline(bpy.types.Operator):
    """Play or pause the animation, or drag the ruler to scrub frames"""

    bl_idname = "view3d.mw_particle_timeline"
    bl_label = "Particle Timeline"
    bl_options = {"INTERNAL", "BLOCKING"}

    def invoke(self, context, event):
        hit = Timeline(context).pick(event.mouse_region_x, event.mouse_region_y)
        if hit is None:
            return {"PASS_THROUGH"}
        if hit == "PLAY":
            return bpy.ops.screen.mw_particle_playback()

        self.playing = context.screen.is_animation_playing
        self.original = context.scene.frame_current, context.scene.frame_subframe
        if self.playing:
            bpy.ops.screen.animation_play()
        self.seek(context, event)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def seek(self, context, event):
        timeline = Timeline(context)
        if not timeline.visible:
            return
        frame = timeline.frame_at(event.mouse_region_x)
        if context.scene.frame_current != frame or context.scene.frame_subframe:
            context.scene.frame_set(frame)
            context.area.tag_redraw()

    def cancel(self, context):
        frame, subframe = self.original
        context.scene.frame_set(frame, subframe=subframe)
        if self.playing and not context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            self.seek(context, event)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.seek(context, event)
            if self.playing and not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class TimelineGizmo(bpy.types.Gizmo):
    bl_idname = "VIEW3D_GT_mw_particle_timeline"
    __slots__ = ("hover",)

    def setup(self):
        self.hover = None
        self.use_draw_modal = True
        self.target_set_operator(ParticleTimeline.bl_idname)

    def draw(self, context):
        Timeline(context).draw(context, self.hover if self.is_highlight else None)

    def test_select(self, context, location):
        hit = Timeline(context).pick(*location)
        if hit != self.hover:
            self.hover = hit
            context.area.tag_redraw()
        return 0 if hit else -1


class TimelineGroup(bpy.types.GizmoGroup):
    bl_idname = "VIEW3D_GGT_mw_particle_timeline"
    bl_label = "Morrowind Particle Timeline"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return context.space_data.show_gizmo and ToggleParticlePlayback.poll(context)

    def setup(self, context):
        self.gizmos.new(TimelineGizmo.bl_idname)


_keymaps = []
_register, _unregister = bpy.utils.register_classes_factory(
    (ToggleParticlePlayback, ParticleTimeline, TimelineGizmo, TimelineGroup)
)


def register():
    _register()
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig:
        # Object Mode runs before Object Non-modal in the viewport. The node editor
        # handles Frames before its own keymap, including over the header and sidebar.
        for name in ("Object Mode", "Frames"):
            keymap = keyconfig.keymaps.new(name=name, space_type="EMPTY")
            item = keymap.keymap_items.new(ToggleParticlePlayback.bl_idname, "SPACE", "PRESS", shift=True)
            _keymaps.append((keymap, item))


def unregister():
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    _unregister()
