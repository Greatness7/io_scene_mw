"""Screen-space drawing and picking for particle effects. Hit targets use the drawn coordinates."""

from contextlib import contextmanager, suppress
from itertools import pairwise, product
from typing import NamedTuple
from functools import cache
from math import cos, pi, sin, sqrt, tau

import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.geometry import intersect_point_line

from .shapes import AXES, Emitter, Force, Plane, Sphere


# The X, Y and Z axis colors.
COLORS = ((1.0, 0.28, 0.32, 1.0), (0.52, 0.9, 0.20, 1.0), (0.19, 0.52, 1.0, 1.0))
DARK = (0.04, 0.10, 0.15, 0.98)
WHITE = (0.95, 0.995, 1.0, 1.0)
CYAN = (0.27, 0.87, 1.0, 1.0)
GOLD = (1.0, 0.73, 0.22, 1.0)
VIOLET = (0.79, 0.60, 1.0, 1.0)
MINT = (0.26, 1.0, 0.73, 1.0)
SUBDUED = (0.60, 0.77, 0.90, 0.76)
CIRCLE = tuple(Vector((cos(i * tau / 80), sin(i * tau / 80))) for i in range(80))
DIMENSIONS = ("Width", "Height", "Depth")

# Pixel sizes at a UI scale of 1. Directions are drawn on a sphere of AIM_RADIUS.
# An aim handle whose tip would cover the center moves to AIM_OFFSET instead.
AIM_RADIUS = 92
AIM_MIN_RADIUS = 16
AIM_OFFSET = Vector((-38, 38))


def _near_line(point, a, b, margin):
    if a == b:
        return False
    closest, fraction = intersect_point_line(point, a, b)
    return 0 <= fraction <= 1 and (point - closest).length < margin


def _silhouette(project, view, world, center, radius):
    """Project the outline of a sphere. Raises ValueError when a perspective eye is inside it."""

    # The apparent rim in perspective is the circle of tangent points,
    # slightly closer to the eye than the equator through the center.
    inverse = (view.view_matrix @ world).inverted()
    if view.is_perspective:
        toward = inverse.translation - center
        if toward.length <= radius:
            raise ValueError("Inside sphere")
        ratio = radius / toward.length
        toward.normalize()
    else:
        toward = inverse.col[2].xyz.normalized()
        ratio = 0

    u = toward.orthogonal().normalized()
    v = toward.cross(u)
    shell = center + toward * (radius * ratio)
    rim = radius * sqrt(1 - ratio * ratio)
    return [project(shell + (u * x + v * y) * rim) for x, y in CIRCLE]


class MoveArrow(NamedTuple):
    start: Vector
    base: Vector
    tip: Vector


def _screen_axis(region, matrix, pivot, direction):
    # Project the axis as a line, not a pair of endpoints at the clip
    # distance. One of those points is usually behind a perspective view.
    p = matrix @ pivot.to_4d()
    if p.w <= 1e-6:
        return None
    d = matrix @ Vector((*direction, 0))
    size = Vector((region.width, region.height))
    axis = (d.xy * p.w - p.xy * d.w) * size
    if axis.length <= 1e-5:
        return None
    origin = (p.xy / p.w + Vector((1, 1))) * size * 0.5
    return origin, axis.normalized()


class Widget:
    """One effect's projected geometry and hit targets, in region pixels.

    Only the active widget has grips. `handles` maps each grip to its position.
    Its keys are "MOVE", "AIM", "TURN", "RADIUS", a DIMENSIONS name for a face
    of the emitter box, or an (i, j) pair for a plane corner or edge midpoint,
    counted in half edges from the center. `arrows` maps an axis index to the
    start, head base and tip of its move arrow.

    Raises ValueError when the shape can't be drawn from this view.
    """

    def __init__(self, context, world, name, shape, active, *, movable=True):
        self.name = name
        self.world = world
        self.shape = shape
        self.active = active
        self.scale = context.preferences.system.ui_scale or 1.0

        self.outline = []
        self.lines = []
        self.vectors = []  # arrows, drawn from start to end
        self.fan = []
        self.handles = {}
        self.arrows = {}
        self.arrow_head_radius = context.preferences.view.gizmo_size * 0.06

        region, view = context.region, context.region_data
        matrix = view.perspective_matrix @ world

        def project(point):
            x, y, _, w = matrix @ point.to_4d()
            if w <= 1e-6:
                raise ValueError("Behind the view")
            return Vector(((1 + x / w) * region.width / 2, (1 + y / w) * region.height / 2))

        if isinstance(shape, Plane):
            center, u, v = shape.frame()
            self.half_edges = u, v
            self.axes = u.normalized(), v.normalized(), shape.normal.normalized()
        else:
            center = shape.center
            self.half_edges = None, None
            self.axes = AXES
        self.local_center = center
        self.center = project(center)

        # Emitter face grips need the arrow tips to avoid covering them.
        if active and movable:
            self._move_arrows(context, project, center, self.axes)

        if isinstance(shape, Plane):
            self._plane(project)
        elif isinstance(shape, Sphere):
            self._sphere(context, project)
        elif isinstance(shape, Force):
            self._force(context, project)
        else:
            self._emitter(context, project, matrix)

        if self.outline:
            self.outline.append(self.outline[0])

        # Pick shape grips before MOVE, then shorten arrows that overlap AIM.
        if active and movable:
            self.handles["MOVE"] = self.center
            if "AIM" in self.handles:
                self._clear_aim_grip(self.handles["AIM"])

    def _move_arrows(self, context, project, center, axes):
        # Match Blender's ED_view3d_pixel_size_no_ui_scale at the pivot.
        # Project the full 3D arrows so tilted axes foreshorten naturally.
        view, region = context.region_data, context.region
        projection = view.perspective_matrix
        pivot = self.world @ center
        depth = (projection @ pivot.to_4d()).w
        extent = min(projection[i].xyz.length for i in (0, 1)) * max(region.width, region.height)
        if not extent:
            return
        length = 2 * depth / extent * context.preferences.view.gizmo_size * self.scale

        inverse = view.view_matrix.inverted()
        toward = (inverse.translation - pivot).normalized() if view.is_perspective else inverse.col[2].xyz
        for index, axis in enumerate(axes):
            direction = self.world.to_3x3() @ axis
            if not direction.length or abs(direction.normalized().dot(toward)) > 0.98:
                continue
            offset = axis * (length / direction.length)

            # Blender's Move stem spans 0.2 to 1.0, with a 0.25 cone on the end.
            with suppress(ValueError):
                self.arrows[index] = MoveArrow(*(project(center + offset * t) for t in (0.2, 1.0, 1.25)))

    def _clear_aim_grip(self, aim):
        # An axis-aligned launch puts the two arrowheads almost exactly on
        # top of one another at Blender's default gizmo size. Leave the aim
        # sphere alone so the gesture still uses its full range.
        gap = 22 * self.scale
        for index, arrow in self.arrows.items():
            tip = arrow.tip
            if (tip - aim).length < gap:
                length = max((aim - self.center).length - gap, 16 * self.scale)
                if (tip - self.center).length > length:
                    factor = length / (tip - self.center).length
                    self.arrows[index] = MoveArrow(*(self.center.lerp(point, factor) for point in arrow))

    def _plane(self, project):
        center = self.local_center
        u, v = self.half_edges

        def at(i, j):
            return project(center + u * i + v * j)

        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        self.outline = [at(*corner) for corner in corners]
        for t in (-0.5, 0, 0.5):
            self.lines.extend(((at(t, -1), at(t, 1)), (at(-1, t), at(1, t))))
        if not self.active:
            return

        for corner in (*corners, (0, -1), (0, 1), (-1, 0), (1, 0)):
            self.handles[corner] = at(*corner)
        edge = at(0, 1)
        self.handles["TURN"] = edge + (edge - self.center).normalized() * (26 * self.scale)

    def _sphere(self, context, project):
        center, radius = self.shape.center, self.shape.radius
        self.outline = _silhouette(project, context.region_data, self.world, center, radius)
        for i in range(3):
            points = [project(center + (AXES[i - 1] * x + AXES[i] * y) * radius) for x, y in CIRCLE]
            self.lines.append(points + points[:1])
        if self.active:
            self.handles["RADIUS"] = max(self.outline, key=lambda p: p.x)

    def _covers_center(self, point):
        return (point - self.center).length < AIM_MIN_RADIUS * self.scale

    def _emitter(self, context, project, matrix):
        # Array emitters have a launch direction but no birth box.
        size = self.shape.size
        if size is not None:
            self._emitter_box(project, size)
        if not self.active:
            return

        # Place AIM first so the face grips leave room for it.
        self._emitter_directions(context.region_data)
        if size is not None:
            self._emitter_grips(context.region, matrix, project, size)

    def _emitter_box(self, project, size):
        half = [axis * (abs(span) / 2) for axis, span in zip(AXES, size)]
        signs = [(-1, 1) if span else (0,) for span in size]

        # Each edge runs along one axis. The signs on the other two locate
        # its midpoint. A collapsed dimension contributes just one position.
        for i, edge in enumerate(half):
            if not size[i]:
                continue

            for a, b in product(signs[i - 1], signs[i - 2]):
                mid = self.shape.center + a * half[i - 1] + b * half[i - 2]

                # A large box can cross the eye plane. Keep the other handles usable.
                with suppress(ValueError):
                    self.lines.append((project(mid - edge), project(mid + edge)))

    def _emitter_directions(self, view):
        # Project the actual range of tilt and azimuth on a fixed-size direction
        # sphere. The spread can be a flat fan, a cone, or a full spherical band.
        shape = self.shape
        to_view = (view.view_matrix @ self.world).to_3x3()

        def tip(tilt_offset, planar_offset):
            ray = (to_view @ shape.ray(tilt_offset, planar_offset)).normalized()
            return self.center + ray.xy * (AIM_RADIUS * self.scale)

        end = tip(0, 0)
        if self._covers_center(end):
            end = self.center + AIM_OFFSET * self.scale
        else:
            self.vectors.append((self.center, end))
        self.handles["AIM"] = end

        tilt = min(abs(shape.tilt_variation), pi)
        planar = min(abs(shape.planar_variation), pi)
        if not tilt and not planar:
            return

        # At each tilt limit, an arc across the planar spread and spokes to its edges and middle.
        tilt_limits = (-tilt, tilt) if tilt else (0,)
        spokes = (-planar, 0, planar) if planar else (0,)
        for t in tilt_limits:
            if planar:
                self.fan.append([tip(t, planar * i / 24) for i in range(-24, 25)])
            for p in spokes:
                self.fan.append((self.center, tip(t, p)))

        # At each planar limit, an arc across the tilt spread.
        if tilt:
            planar_limits = (-planar, planar) if planar else (0,)
            for p in planar_limits:
                self.fan.append([tip(tilt * i / 24, p) for i in range(-24, 25)])

    def _emitter_grips(self, region, matrix, project, size):
        center = self.shape.center
        gap = 19 * self.scale

        for i, axis in enumerate(AXES):
            projected = _screen_axis(region, matrix, center, axis)
            if projected is None:
                continue
            _, direction = projected

            try:
                face = project(center + axis * (abs(size[i]) / 2))
            except ValueError:
                continue  # This face is behind the eye.

            # Keep the grips clear of the arrowheads, even for a point source.
            radius = max((face - self.center).length, 56 * self.scale)
            if i in self.arrows:
                radius = max(radius, (self.arrows[i].tip - self.center).length + gap)

            # Nearly parallel screen axes can put two grips on top of each other.
            grip = self.center + direction * radius
            for occupied in self.handles.values():
                if (grip - occupied).length < gap:
                    grip = self.center + direction * ((occupied - self.center).length + gap)
            self.handles[DIMENSIONS[i]] = grip

    def _force(self, context, project):
        force = self.shape
        if force.cutoff is not None and force.cutoff > 0:
            # Keep the center and directions usable from inside a large cutoff.
            with suppress(ValueError):
                self.outline = _silhouette(project, context.region_data, self.world, force.center, force.cutoff)

        self._directions(context.region_data)

        if self.active and self.outline:
            # Keep a small cutoff handle clear of the center and axis tip.
            occupied = (self.center, *self.handles.values())
            edges = [p for p in self.outline if all((p - q).length > 18 * self.scale for q in occupied)]
            if edges:
                self.handles["RADIUS"] = max(edges, key=lambda p: p.x)

    def _directions(self, view):
        # Arrows show direction at a readable size regardless of zoom.
        # Only the cutoff outline represents a distance in the scene.
        force = self.shape
        scale = self.scale * (1 if self.active else 0.65)

        if force.direction is None:
            for ray in CIRCLE[5::10]:
                self._force_arrow(ray * 40, ray * 72, scale)
            return

        to_view = (view.view_matrix @ self.world).to_3x3()
        axis = (to_view @ force.direction).normalized()
        tip = self.center + axis.xy * (scale * AIM_RADIUS)

        # An end-on or zero-length axis still needs a separate hit target.
        if self.active:
            if self._covers_center(tip):
                tip = self.center + AIM_OFFSET * scale
            self.handles["AIM"] = tip

        if axis.length:
            self._direction_ring(axis, scale)
        if tip != self.center:
            self.lines.append((self.center, tip))

    def _force_arrow(self, start, end, scale):
        a = self.center + start * scale
        b = self.center + end * scale

        # Foreshortening can leave too little room for the arrowhead.
        if (a - b).length > 10 * scale:
            self.vectors.append((b, a) if self.shape.reversed else (a, b))

    def _direction_ring(self, axis, scale):
        # Keep opposite arrows separated on screen, even edge-on.
        u = Vector((-axis.y, axis.x, 0)).normalized() if axis.xy.length else AXES[0]
        v = axis.cross(u)
        ring = [self.center + (u * x + v * y).xy * (scale * 38) for x, y in CIRCLE]
        self.lines.append(ring + ring[:1])

        if self.shape.symmetry == "CYLINDRICAL":
            for x, y in CIRCLE[5::10]:
                ray = (u * x + v * y).xy
                self._force_arrow(ray * 38, ray * 74, scale)
            if axis.xy.length:
                self.lines.append((self.center - axis.xy * (scale * 65), self.center))
            return

        # Planar gravity acts in one direction. A planar bomb acts on both sides.
        if axis.xy.length > 0.2:
            for sign in (1, -1) if self.shape.bomb else (1,):
                for offset in (u.xy, -u.xy):
                    start = offset * 38
                    self._force_arrow(start, start + axis.xy * (sign * 52), scale)
        else:
            self._end_on_directions(axis.z, scale)

    def _end_on_directions(self, depth, scale):
        # End-on vectors use a dot toward the viewer and a cross away.
        force = self.shape
        for sign in (-1, 1):
            point = self.center + Vector((sign * 38, 0)) * scale
            toward = depth * (sign if force.bomb else 1) > 0

            if toward != force.reversed:
                dot = [point + p * (3 * scale) for p in CIRCLE[::4]]
                self.lines.append(dot + dot[:1])
            else:
                for y in (-5, 5):
                    delta = Vector((5, y)) * scale
                    self.lines.append((point - delta, point + delta))

    def pick(self, point):
        """Return the hit target under `point`, or None. The whole outline selects the widget."""
        for kind, position in self.handles.items():
            if (position - point).length < 9 * self.scale:
                return kind

        for index, (start, base, tip) in self.arrows.items():
            if _near_line(point, start, base, 7 * self.scale) or _near_line(
                point, base, tip, max(7, self.arrow_head_radius) * self.scale
            ):
                return index

        if isinstance(self.shape, Force) and (point - self.center).length < 12 * self.scale:
            return "SELECT"
        for line in (self.outline, *self.lines, *self.vectors):
            if any(_near_line(point, a, b, 5 * self.scale) for a, b in pairwise(line)):
                return "SELECT"
        return None


@cache
def stroke_batch():
    """One reusable quad for round strokes, dots and arrowheads in region pixels."""
    interface = gpu.types.GPUStageInterfaceInfo("mw_particle_stroke")
    interface.smooth("VEC2", "pixel")
    interface.flat("FLOAT", "span")
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC2", "corner")
    info.vertex_out(interface)
    info.fragment_out(0, "VEC4", "fragColor")
    info.push_constant("MAT4", "ModelViewProjectionMatrix")
    info.push_constant("VEC4", "segment")
    info.push_constant("VEC4", "color")
    info.push_constant("FLOAT", "radius")
    info.push_constant("BOOL", "arrowhead")
    info.push_constant("BOOL", "srgbTarget")

    # Orient the quad along the stroke. Leave room beyond the silhouette for
    # partial coverage, including both caps of a zero-length stroke (a dot).
    info.vertex_source("""
void main() {
    vec2 delta = segment.zw - segment.xy;
    span = length(delta);
    vec2 axis = span > 0.0 ? delta / span : vec2(1.0, 0.0);
    float pad = radius + 1.0;
    pixel = vec2(mix(-pad, span + pad, corner.x), corner.y * pad);
    vec2 pos = segment.xy + axis * pixel.x + vec2(-axis.y, axis.x) * pixel.y;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 0.0, 1.0);
}
""")

    # The tip is an isosceles triangle with its base at x = 0. Blender supplies
    # srgbTarget at bind time, just as it does for the built-in line shader.
    info.fragment_source("""
void main() {
    float dist;
    if (arrowhead) {
        vec2 normal = normalize(vec2(radius, span));
        float side = dot(vec2(pixel.x - span, abs(pixel.y)), normal);
        dist = max(-pixel.x, side);
    } else {
        vec2 nearest = vec2(clamp(pixel.x, 0.0, span), 0.0);
        dist = length(pixel - nearest) - radius;
    }
    float coverage = clamp(0.5 - dist / max(1.0, fwidth(dist)), 0.0, 1.0);
    vec3 rgb = color.rgb;
    if (srgbTarget) {
        rgb = mix(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), rgb));
    }
    fragColor = vec4(rgb, color.a * coverage);
}
""")
    shader = gpu.shader.create_from_info(info)
    corners = ((0, -1), (1, -1), (0, 1), (1, 1))
    return shader, batch_for_shader(shader, "TRI_STRIP", {"corner": corners})


@contextmanager
def alpha_blend():
    previous = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        yield
    finally:
        gpu.state.blend_set(previous)


class Canvas:
    def __init__(self, context):
        self.scale = context.preferences.system.ui_scale or 1.0
        self.solid = gpu.shader.from_builtin("UNIFORM_COLOR")
        self.poly = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")

    def fill(self, points, color):
        shader = self.solid
        triangles = [(0, i - 1, i) for i in range(2, len(points))]
        batch = batch_for_shader(shader, "TRIS", {"pos": [p.to_3d() for p in points]}, indices=triangles)
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)

    def stroke(self, start, end, radius, color, *, arrowhead=False):
        shader, batch = stroke_batch()
        shader.bind()
        shader.uniform_float("segment", (*start, *end))
        shader.uniform_float("radius", radius * self.scale)
        shader.uniform_float("color", color)
        shader.uniform_bool("arrowhead", arrowhead)
        batch.draw(shader)

    def line(self, points, color, width=1.5):
        if len(points) == 2:
            if points[0] != points[1]:
                self.stroke(*points, width / 2, color)
            return

        # Keep connected outlines in one draw without overlapping round caps.
        shader = self.poly
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [p.to_3d() for p in points]})
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", width * self.scale)
        shader.uniform_float("color", color)
        batch.draw(shader)

    def dot(self, point, radius, color):
        self.stroke(point, point, radius, color)


def _force_tint(widget, hover):
    if hover == "SELECT":
        return WHITE
    shape = widget.shape
    tint = GOLD if shape.bomb else VIOLET
    if not shape.strength or (shape.cutoff is not None and shape.cutoff <= 0):
        tint = SUBDUED
    return tint if widget.active else (*tint[:3], 0.68)


class _WidgetCanvas(Canvas):
    def constraint(self, context, drag):
        direction = drag.constraint_direction()
        if direction is None:
            return
        region = context.region
        projected = _screen_axis(region, context.region_data.perspective_matrix, drag.pivot, direction)
        if projected:
            origin, axis = projected
            span = axis * Vector((region.width, region.height)).length
            self.line((origin - span, origin + span), (*COLORS[drag.axis][:3], 0.8), 1.25)

    def arrow(self, start, tip, tint, *, size=1.0):
        direction = (tip - start).normalized() * (self.scale * size)
        for color, width, pad in ((DARK, 4, 1.25), (tint, 2.25, 0)):
            base = tip - direction * (12 + pad)
            self.line((start, base), color, width * size)
            self.stroke(base, tip + direction * pad, (4 + pad) * size, color, arrowhead=True)

    def emitter(self, widget, hover):
        active = widget.active
        border = MINT if active else (*MINT[:3], 0.65)
        for line in widget.lines:
            self.line(line, DARK, 3.2 if active else 2.5)
            self.line(line, WHITE if hover == "SELECT" else border, 1.4 if active else 1.2)
        if not active:
            return

        for line in widget.fan:
            self.line(line, (*GOLD[:3], 0.72), 1.3)
        for a, b in widget.vectors:
            self.arrow(a, b, GOLD)
        if not widget.vectors:
            # The launch direction points at the viewer. Connect the offset aim handle instead.
            self.line((widget.center, widget.handles["AIM"]), GOLD)
        self.dot(widget.center, 5, MINT)

    def force(self, widget, tint):
        if widget.outline:
            self.line(widget.outline, DARK, 3.5)
            self.line(widget.outline, tint, 1.6)
        for points in widget.lines:
            self.line(points, tint)
        for a, b in widget.vectors:
            self.arrow(a, b, tint, size=0.86 if widget.active else 0.65)
        self.dot(widget.center, 9, DARK)
        self.dot(widget.center, 7, tint)

    def collider(self, widget, hover):
        active = widget.active
        plane = isinstance(widget.shape, Plane)
        if plane:
            alpha = 0.16 if active else 0.06
            color = (0.47, 0.88, 1.0, 0.37 if active else 0.19)
        else:
            alpha = 0.09 if active else 0.03
            color = (0.36, 0.84, 0.97, 0.76) if active else (0.60, 0.77, 0.90, 0.47)

        self.fill(widget.outline[:-1], (0.10, 0.73, 0.93, alpha))
        for line in widget.lines:
            self.line(line, color, 1 if plane else 1.3)
        self.line(widget.outline, DARK, 3.6 if active else 2.5)
        border = CYAN if active else SUBDUED
        self.line(widget.outline, WHITE if hover == "SELECT" else border, 2 if active else 1.3)

        if active:
            if plane:
                self.line((widget.handles[0, 1], widget.handles["TURN"]), GOLD)
            else:
                self.line((widget.center, widget.handles["RADIUS"]), CYAN)

    def draw(self, widget, hover):
        if isinstance(widget.shape, Emitter):
            self.emitter(widget, hover)
            tint = MINT
        elif isinstance(widget.shape, Force):
            tint = _force_tint(widget, hover)
            self.force(widget, tint)
        else:
            self.collider(widget, hover)
            tint = CYAN

        if not widget.active:
            return

        for index, (start, base, tip) in widget.arrows.items():
            color = WHITE if hover == index else COLORS[index]
            self.line((start, base), color, 2)
            self.stroke(base, tip, widget.arrow_head_radius, color, arrowhead=True)

        for kind, point in widget.handles.items():
            radius = (6 if kind == "MOVE" else 4.5) + (2 if hover == kind else 0)
            color = _handle_color(widget, kind, tint)
            self.dot(point, radius + 1.6, DARK)
            self.dot(point, radius, WHITE)
            self.dot(point, radius - 1.4, color)


def _handle_color(widget, kind, tint):
    if kind == "MOVE":
        return DARK
    if kind in DIMENSIONS:
        return COLORS[DIMENSIONS.index(kind)]
    if kind == "TURN" or (kind == "AIM" and isinstance(widget.shape, Emitter)):
        return GOLD
    return tint


def draw_widgets(context, widgets, drag, hover):
    """Draw `widgets` in order. `drag` is the gesture in progress, `hover` a (widget name, handle) pair."""
    if not widgets:
        return
    canvas = _WidgetCanvas(context)
    with alpha_blend():
        if drag:
            canvas.constraint(context, drag)
        for widget in widgets:
            handle = hover[1] if hover and hover[0] == widget.name else None
            canvas.draw(widget, handle)
