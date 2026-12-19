"""Viewport editing of the active particle tree. Only a confirmed gesture changes source data."""

import math
from dataclasses import dataclass, field, replace

import bpy
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils as view
from mathutils import Matrix, Vector

from . import emitters, graph, initial, runtime
from .simulation import follow_anchor
from .overlay import AIM_MIN_RADIUS, AIM_RADIUS, DIMENSIONS, Widget, draw_widgets, stroke_batch
from .shapes import AXES, Emitter, Force, Plane, Sphere, emitter_of, force_of, shape_of


@dataclass(slots=True)
class _HiddenTransforms:
    owner: int | None
    switches: set[str] = field(default_factory=set)

    def matches(self, context) -> bool:
        tree = _widget_tree(context)
        node = tree.nodes.active if tree else None
        if not node or not node.select or node.as_pointer() != self.owner:
            return False
        return context.active_object.select_get()

    def sync(self, space, switches: tuple[str, ...]) -> None:
        # Changing tools can replace the tool gizmo with the persistent object
        # transforms. Restore only the switches we turned off in this viewport.
        for name in self.switches.difference(switches):
            setattr(space, name, True)
            self.switches.remove(name)

        for name in switches:
            if getattr(space, name):
                setattr(space, name, False)
                self.switches.add(name)


# One modal gesture, drawn in all views of its pool. Keep only values here,
# never node or object wrappers that could outlive undo or a file load.
_drag = None
_keymaps = []
_hidden_transforms: dict[int, _HiddenTransforms] = {}  # SpaceView3D pointer -> switches we turned off

TRANSFORM_KEYS = ("G", "R", "S")
DIGITS = ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")


def redraw(context):
    if not context.screen:
        return
    for area in context.screen.areas:
        if area.type == "VIEW_3D" or area.ui_type == graph.TREE:
            area.tag_redraw()


def _widget_tree(context):
    """Return the active pool's tree when this 3D View shows its widgets, otherwise None."""
    space = context.space_data
    if (
        context.area is None
        or context.area.type != "VIEW_3D"
        or context.region_data is None
        or context.mode != "OBJECT"
        or not context.window_manager.mw_particle_widgets
        or not space.show_gizmo
        or not space.overlay.show_overlays
    ):
        return None

    ob = graph.particle_object(context)
    if ob is None:
        return None
    if not graph.is_editable(ob) or not ob.visible_get(viewport=space):
        return None

    # Edit only a local tree that no other object shares. The editor copies a shared tree when it opens.
    tree = ob.mw.particle_tree
    if tree is None or graph.needs_copy(tree):
        return None

    # The widgets belong to the particle editor. While no editor shows
    # this tree, G, R and S keep their usual object transforms.
    for area in context.screen.areas:
        if area.ui_type == graph.TREE and area.spaces.active.node_tree == tree:
            return tree
    return None


def _transform_switches(context) -> tuple[str, ...]:
    # Blender draws either the active tool's gizmo or the persistent object
    # transforms. Leave other tools, navigation and the master switch alone.
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT")
    if tool and tool.widget:
        if tool.widget in {"VIEW3D_GGT_xform_gizmo", "VIEW3D_GGT_xform_cage", "VIEW3D_GGT_xform_shear"}:
            return ("show_gizmo_tool",)
        return ()
    if context.space_data.show_gizmo_context:
        return ("show_gizmo_object_translate", "show_gizmo_object_rotate", "show_gizmo_object_scale")
    return ()


def _restore_transforms(keys):
    # A viewport can be behind another editor or on an inactive workspace.
    # Reacquire it by pointer instead of keeping RNA wrappers across layout changes.
    if not keys:
        return
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                key = space.as_pointer()
                if key in keys:
                    for name in _hidden_transforms[key].switches:
                        setattr(space, name, True)
                    area.tag_redraw()
    for key in keys:
        del _hidden_transforms[key]


@persistent
def _release_transforms(*_args):
    # Temporary viewport settings must not be written to the .blend.
    _restore_transforms(set(_hidden_transforms))


def _watch_transforms(context, node):
    space = context.space_data
    key = space.as_pointer()
    owner = node.as_pointer() if node else None
    if key in _hidden_transforms:
        _hidden_transforms[key].owner = owner
    elif node and context.active_object.select_get() and any(getattr(space, name) for name in _transform_switches(context)):
        _hidden_transforms[key] = _HiddenTransforms(owner)
    else:
        return
    if not bpy.app.timers.is_registered(_sync_transforms):
        bpy.app.timers.register(_sync_transforms)


def _sync_transforms():
    # Draw callbacks can't write viewport settings, and stop being called
    # altogether when the editor closes or widgets are disabled.
    context = bpy.context
    keep = set()

    for window in context.window_manager.windows:
        for area in window.screen.areas:
            space = area.spaces.active
            key = space.as_pointer()
            state = _hidden_transforms.get(key)
            if state is None:
                continue

            # Selection and the active tool belong to the window that owns this view.
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is None:
                continue

            with context.temp_override(window=window, area=area, region=region):
                if not state.matches(context):
                    continue
                switches = _transform_switches(context)

            state.sync(space, switches)
            if state.switches:
                keep.add(key)

    # An area can still exist behind another editor after it stops drawing widgets.
    _restore_transforms(_hidden_transforms.keys() - keep)
    return 0.1 if _hidden_transforms else None


def pool_world(ob):
    """Use the viewport solver's latched transform even when no sprite is visible."""
    world = runtime.anchored_world(ob)
    return Matrix(world.tolist()) if world is not None else ob.matrix_world.copy()


def emitter_world(ob, world):
    """Return the emitter's world transform, given the pool's drawn `world`."""
    prop = ob.mw.particles
    matrix = Matrix(emitters.emitter_world_matrix(prop.emitter, prop.emitter_bone))

    # An emitter under the pool's own non-following anchor moves with the latched
    # pool. An emitter under another anchor keeps its Blender transform.
    anchor = follow_anchor(prop.emitter, include_self=True)
    if anchor is not None and anchor == follow_anchor(ob):
        matrix = world @ ob.matrix_world.inverted() @ matrix
    return matrix


def _movable_emitter(ob):
    """Whether G can move the emitter object itself.

    Only a local Empty qualifies. Moving the pool's parent, a bone or an anchor
    would move more than the emitter. A lock, constraint or animation means
    something else controls the location. Array emitters launch from vertices
    or segments instead.
    """
    prop = ob.mw.particles
    emitter = prop.emitter
    return (
        emitter is not None
        and emitter.type == "EMPTY"
        and prop.controller_type != "NiBSPArrayController"
        and not prop.emitter_bone
        and emitter != ob.parent
        and graph.is_editable(emitter)
        and not emitter.constraints
        and not emitter.animation_data
        and not any(emitter.lock_location)
        and not emitter.hide_select
        and follow_anchor(emitter, include_self=True) != emitter
    )


def _check_emitter_move(ob):
    message = "Move the emitter object directly. G here requires a dedicated, unlocked emitter Empty"
    if not _movable_emitter(ob):
        raise ValueError(message)

    # Only scan users on a move, never on every draw. A child or another
    # controller can depend on the same Empty even when it isn't selected.
    emitter = ob.mw.particles.emitter
    users = bpy.data.user_map(subset={emitter})[emitter]
    if any(isinstance(user, bpy.types.Object) and user != ob for user in users):
        raise ValueError(message)


def _widgets(context, tree):
    """Build the widgets of the tree's connected effects, with the active widget last."""
    try:
        chains = graph.paths(tree)
    except ValueError:
        # The editor's header reports the broken link.
        return []

    ob = context.active_object
    prop = ob.mw.particles
    active_node = tree.nodes.active

    # Draw the birth box behind overlapping effects so their outlines get first pick.
    nodes = []
    if prop.controller_present and prop.emitter:
        has_box = prop.controller_type != "NiBSPArrayController" and any(
            (prop.emitter_width, prop.emitter_height, prop.emitter_depth)
        )
        for node in graph.nodes_of(tree, "Emitter"):
            if has_box or (node == active_node and node.select):
                nodes.append(node)

    # Of the modifiers, only the forces have a place in the scene.
    nodes.extend(node for node in chains["modifiers"] if node.modifier.modifier_type in {"NiGravity", "NiParticleBomb"})
    nodes.extend(chains["colliders"])
    if not nodes:
        return []

    world = pool_world(ob)
    widgets = []
    for node in nodes:
        if node.mute:
            continue
        active = node == active_node and node.select
        try:
            widgets.append(_widget(context, ob, world, tree, node, active))
        except (KeyError, ValueError):
            # A missing bone, degenerate geometry or a widget behind the view
            # leaves the raw inputs editable in the node.
            continue

    # Draw the active widget on top, and pick it first.
    return sorted(widgets, key=lambda widget: widget.active)


def _widget(context, ob, world, tree, node, active):
    # A gesture shows its temporary shape until it's confirmed.
    if _drag and _drag.matches(tree, node):
        shape = _drag.current
    elif node.role == "Emitter":
        shape = emitter_of(ob.mw.particles)
    elif node.role == "modifiers":
        shape = force_of(node.modifier)
    else:
        shape = shape_of(node.collider)

    if isinstance(shape, Emitter):
        return Widget(context, emitter_world(ob, world), node.name, shape, active, movable=_movable_emitter(ob))
    return Widget(context, world, node.name, shape, active)


def _active_widget(widgets):
    return widgets[-1] if widgets and widgets[-1].active else None


def _pick(widgets, mouse):
    for widget in reversed(widgets):
        handle = widget.pick(mouse)
        if handle is not None:
            return widget, handle
    return None, None


def _mouse(event):
    return Vector((event.mouse_region_x, event.mouse_region_y))


def _key_refusal(shape, key):
    """Explain why the G, R or S key can't transform `shape`, or return None."""
    if key == "R":
        if isinstance(shape, Sphere) or (isinstance(shape, Force) and shape.direction is None):
            return "Spherical shapes have no rotation"
        if isinstance(shape, Force) and not shape.direction.length:
            return "Set a nonzero direction before rotating"
    elif key == "S":
        if isinstance(shape, Force) and (shape.cutoff is None or shape.cutoff <= 0):
            return "Only bombs with decay and a positive cutoff have a radius to scale"
        if isinstance(shape, Emitter) and shape.size is None:
            return "Array emission uses vertices or segments instead of a birth box"
        if isinstance(shape, Emitter) and not shape.size.length:
            return "Drag a colored face grip to give the emitter a size before scaling"
    return None


def _sweep(start, end):
    """Signed angle swept around the pivot on screen."""
    return math.atan2(start.x * end.y - start.y * end.x, start.dot(end))


def _snap_angle(context, event, angle):
    if not event.ctrl:
        return angle

    # Blender 3.6 has no angle increment settings. Fall back to 5 degrees, or 1 with Shift.
    tools = context.scene.tool_settings
    if event.shift:
        step = getattr(tools, "snap_angle_increment_3d_precision", math.radians(1))
    else:
        step = getattr(tools, "snap_angle_increment_3d", math.radians(5))
    return round(angle / step) * step


def _grid_step(context, event):
    """The distance that Ctrl snaps to. Shift snaps to a tenth of the grid."""
    return context.space_data.overlay.grid_scale * (0.1 if event.shift else 1)


def _numeric(event, text):
    """Apply a digit, decimal point, minus or backspace key to typed text."""
    if event.type in DIGITS:
        return text + str(DIGITS.index(event.type))
    if event.type.startswith("NUMPAD_") and event.type[-1].isdigit():
        return text + event.type[-1]
    if event.type in {"PERIOD", "NUMPAD_PERIOD"} and "." not in text:
        return text + "."
    if event.type in {"MINUS", "NUMPAD_MINUS"}:
        return text[1:] if text.startswith("-") else "-" + text
    if event.type == "BACK_SPACE":
        return text[:-1]
    return text


class Drag:
    """Map a handle drag or keyboard transform to a shape relative to the starting one.

    `handle` is the G, R or S key, or a hit target of the widget, as `Widget` describes.
    Only a key gesture takes axis keys and typed values. Press R again
    to switch to unconstrained trackball rotation and back.
    """

    def __init__(self, context, node, widget, handle, mouse):
        self.tree = node.id_data.as_pointer()
        self.node = node.as_pointer()
        self.original = self.current = widget.shape
        self.world = widget.world
        self.keyboard = handle in TRANSFORM_KEYS
        self.local_axis = self.corner = self.size_axis = None

        # Keyboard transforms start unconstrained. A picked grip already
        # identifies a local axis, a plane corner or an emitter dimension.
        match handle:
            case "G" | "MOVE":
                self.mode = "MOVE"
            case 0 | 1 | 2:
                self.mode = "MOVE"
                self.local_axis = handle
            case "R" | "TURN":
                self.mode = "ROTATE"
                if handle == "TURN":
                    self.local_axis = 2
            case "S" | "RADIUS":
                self.mode = "SCALE"
            case "AIM":
                self.mode = "AIM"
            case (i, j):
                self.mode = "RESIZE"
                self.corner = (i, j)
            case name if name in DIMENSIONS:
                self.mode = "SIZE"
                self.size_axis = DIMENSIONS.index(name)
            case _:
                raise ValueError(f"Unknown particle handle: {handle}")

        self.emitter = None
        if isinstance(self.original, Emitter):
            ob = context.active_object
            self.emitter = ob.mw.particles.emitter.as_pointer()
            if self.mode == "MOVE":
                _check_emitter_move(ob)
        self.inverse = self.world.inverted()

        self.center, self.axes = widget.local_center, widget.axes
        self.u, self.v = widget.half_edges
        self.pivot = self.world @ self.center
        self.screen = view.location_3d_to_region_2d(context.region, context.region_data, self.pivot)
        if self.screen is None:
            raise ValueError("The widget is behind the view")

        # Shift slows `mouse` down for precision. `cursor` is where the mouse really is.
        self.start = self.mouse = self.cursor = mouse
        self.axis = None
        self.typed = ""
        self.status = ""

    def matches(self, tree, node):
        return tree.as_pointer() == self.tree and node.as_pointer() == self.node

    def write(self, ob, node):
        if isinstance(self.original, Emitter):
            prop = ob.mw.particles
            if prop.emitter is None or prop.emitter.as_pointer() != self.emitter:
                raise ValueError("The emitter changed during the gesture")

            if self.mode == "MOVE":
                _check_emitter_move(ob)

                # The drag is in emitter space. Convert to parent coordinates
                # without decomposing or rewriting the object's rotation and scale.
                prop.emitter.location += prop.emitter.matrix_basis.to_3x3() @ self.current.center
                initial.check_edit(ob)
            else:
                self.current.write(prop)
        else:
            self.current.write(node.modifier if node.role == "modifiers" else node.collider)

    def update(self, context, event):
        if event.type == "MOUSEMOVE":
            cursor = _mouse(event)
            precision = 1 / 30 if self.mode == "TRACKBALL" else 0.1
            self.mouse = self.mouse + (cursor - self.cursor) * (precision if event.shift else 1)
            self.cursor = cursor
        elif event.value == "PRESS" and self.keyboard:
            self._press(event)

        value = None
        if self.typed:
            # A sign or a decimal point alone counts as zero.
            value = 0 if self.typed in {"-", ".", "-."} else float(self.typed)
            if abs(value) > 1e12:
                raise ValueError("Type a smaller number")

        match self.mode:
            case "MOVE":
                self.current = self._move(context, value, event)
            case "ROTATE":
                self.current = self._rotate(context, value, event)
            case "TRACKBALL":
                self.current = self._trackball(context, event)
            case "SCALE":
                self.current = self._scale(value, event)
            case "RESIZE":
                self.current = self._resize(context, event)
            case "AIM":
                self.current = self._aim(context, event)
            case "SIZE":
                self.current = self._size(context, event)

    def _axis_keys(self):
        if not self.keyboard or self.mode == "TRACKBALL":
            return ()
        if self.mode != "SCALE" or isinstance(self.original, Emitter):
            return ("X", "Y", "Z")
        return ("X", "Y") if isinstance(self.original, Plane) else ()

    def constraint_direction(self):
        # G and R constrain to a world axis. S constrains to one of the shape's own axes.
        if self.axis is None:
            return None
        if self.mode == "SCALE":
            return self.world.to_3x3() @ self.axes[self.axis]
        return AXES[self.axis]

    def _press(self, event):
        """Switch rotation mode, constrain an axis or edit a typed value."""
        if event.type == "R" and self.mode in {"ROTATE", "TRACKBALL"}:
            if not event.is_repeat:
                # Like blenderCS physics placement, continue from the current pose
                # and cursor. Only confirmation writes the new orientation.
                self.mode = "TRACKBALL" if self.mode == "ROTATE" else "ROTATE"
                self.original = self.current
                self.start = self.mouse = self.cursor
                self.axis = None
                self.typed = ""
        elif self.mode == "TRACKBALL":
            return
        elif event.type in self._axis_keys():
            # Pressing the same axis again removes the constraint.
            axis = "XYZ".index(event.type)
            self.axis = None if axis == self.axis else axis
        elif event.type == "C":
            self.axis = None
        else:
            self.typed = _numeric(event, self.typed)

    def _readout(self, title, value, unit=""):
        axis = f" {'XYZ'[self.axis]}" if self.axis is not None else ""
        amount = f"[{self.typed}]" if self.typed else f"{value:.4g}"
        self.status = f"{title}{axis}    {amount}{unit}"

    def header(self, name):
        parts = [self.status, name] if self.status else [name]
        axes = self._axis_keys()
        if axes:
            labels = " / ".join(DIMENSIONS[: len(axes)]) if self.mode == "SCALE" else "Axis"
            parts.append(f"{' / '.join(axes)}   {labels}")

        if self.keyboard and self.mode == "ROTATE":
            parts.append("R   Trackball")
        elif self.mode == "TRACKBALL":
            parts.append("R   Rotate")
        return "     ".join((*parts, "Shift   Precision", "Ctrl   Snap", "Esc   Cancel"))

    def _delta(self, context, direction=None):
        region, rv = context.region, context.region_data
        start = view.region_2d_to_location_3d(region, rv, self.start, self.pivot)
        end = view.region_2d_to_location_3d(region, rv, self.mouse, self.pivot)
        delta = end - start
        if direction is None:
            return delta

        # Project onto the visible part of the constrained axis. An end-on
        # axis uses vertical mouse motion, as in blenderCS transform gestures.
        normal = rv.view_rotation @ AXES[2]
        projected = direction - normal * direction.dot(normal)
        if projected.length < 0.05:
            up = view.region_2d_to_location_3d(region, rv, self.start + Vector((0, 1)), self.pivot)
            return direction * ((self.mouse.y - self.start.y) * (up - start).length)
        return direction * (delta.dot(projected) / projected.length_squared)

    def _move(self, context, value, event):
        if self.local_axis is not None:
            direction = (self.world.to_3x3() @ self.axes[self.local_axis]).normalized()
        elif self.axis is not None:
            direction = AXES[self.axis]
        else:
            direction = None

        if value is not None:
            # A typed distance without an axis moves along X.
            delta = (direction if direction is not None else AXES[0]) * value
        else:
            delta = self._delta(context, direction)
            if event.ctrl:
                step = _grid_step(context, event)
                if direction is None:
                    delta = Vector(tuple(round(c / step) * step for c in delta))
                else:
                    delta = direction * (round(delta.dot(direction) / step) * step)

        if direction is not None:
            self._readout("Move", delta.dot(direction))
        elif self.typed:
            self._readout("Move", value)
        else:
            self.status = "Move    " + "   ".join(f"{key} {c:.3g}" for key, c in zip("XYZ", delta))
        return self.original.moved(self.inverse.to_3x3() @ delta)

    def _rotate(self, context, value, event):
        toward = context.region_data.view_rotation @ AXES[2]
        if self.local_axis is not None:
            axis = (self.world.to_3x3() @ self.axes[self.local_axis]).normalized()
        elif self.axis is not None:
            axis = AXES[self.axis]
        else:
            axis = toward

        if value is not None:
            angle = math.radians(value)
        else:
            angle = _sweep(self.start - self.screen, self.mouse - self.screen)
            if axis.dot(toward) < 0:
                angle = -angle
            angle = _snap_angle(context, event, angle)

        self._readout("Rotate", math.degrees(angle), "°")
        return self._rotate_about(axis, angle)

    def _trackball(self, context, event):
        # Blender's InputTrackBall and applyTrackballValue_calc_axis_angle
        # combine both mouse offsets into a single rotation in the view plane.
        delta = (self.mouse - self.start) * 0.01
        right = _snap_angle(context, event, -delta.y)
        up = _snap_angle(context, event, delta.x)
        self.status = f"Trackball    {math.degrees(right):.2f}°    {math.degrees(up):.2f}°"
        axis = context.region_data.view_rotation @ Vector((right, up, 0))
        return self._rotate_about(axis, axis.length)

    def _rotate_about(self, axis, angle):
        if not angle:
            return self.original

        # A mirrored transform changes the handedness of the local rotation.
        local = self.inverse.to_3x3() @ axis
        if self.world.is_negative:
            angle = -angle
        return self.original.rotated(Matrix.Rotation(angle, 3, local))

    def _scale(self, value, event):
        if value is None:
            # Scale by the distance from the pivot. A gesture that starts on
            # the pivot has no distance to compare, so it uses horizontal motion.
            start = (self.start - self.screen).length
            if start < 3:
                value = 1 + (self.mouse.x - self.start.x) / 100
            else:
                value = (self.mouse - self.screen).length / start
            if event.ctrl:
                value = round(value, 2 if event.shift else 1)

        factor = max(abs(value), 0.001)
        if self.keyboard:
            self._readout("Scale", factor, "×")

        if isinstance(self.original, Sphere):
            return replace(self.original, radius=self.original.radius * factor)
        if isinstance(self.original, Force):
            return replace(self.original, cutoff=self.original.cutoff * factor)
        if isinstance(self.original, Emitter):
            return self.original.scaled(factor, self.axis)

        width = 1 if self.axis == 1 else factor
        height = 1 if self.axis == 0 else factor
        return self.original.scaled(width, height)

    def _plane_point(self, context, mouse):
        """Return where the mouse ray meets the plane in model space, or None when it's edge-on."""
        region, rv = context.region, context.region_data
        normal = self.axes[2]
        ray = self.inverse.to_3x3() @ view.region_2d_to_vector_3d(region, rv, mouse)
        if abs(normal.dot(ray.normalized())) < 0.04:
            return None

        origin = self.inverse @ view.region_2d_to_origin_3d(region, rv, mouse, clamp=max(1, rv.view_distance * 4))
        return origin + ray * (normal.dot(self.center - origin) / normal.dot(ray))

    def _resize(self, context, event):
        # Each edge moves perpendicular to its opposite edge in parameter space.
        # Leave the opposite edge or corner fixed, even on skewed imports.
        start = self._plane_point(context, self.start)
        end = self._plane_point(context, self.mouse)
        if start is None or end is None:
            delta = self.inverse.to_3x3() @ self._delta(context)
        else:
            delta = end - start

        i, j = self.corner
        plane = self.original
        width_scale = max(0.001, 1 + i * 0.5 * plane.x.dot(delta) / plane.x.dot(self.u))
        height_scale = max(0.001, 1 + j * 0.5 * plane.y.dot(delta) / plane.y.dot(self.v))
        if event.ctrl:
            digits = 2 if event.shift else 1
            width_scale = max(0.001, round(width_scale, digits))
            height_scale = max(0.001, round(height_scale, digits))

        # Shift the center by the change in each half-edge to hold the far side still.
        shift = self.u * (i * (width_scale - 1)) + self.v * (j * (height_scale - 1))
        return plane.scaled(width_scale, height_scale).moved(shift)

    def _aim(self, context, event):
        if self.mouse == self.start:
            self.status = ""
            return self.original

        # The mouse delta starts at zero even if the handle was grabbed off-center.
        to_view = (context.region_data.view_matrix @ self.world).to_3x3()
        original = self.original.direction
        radius = AIM_RADIUS * (context.preferences.system.ui_scale or 1.0)
        if original.length:
            axis = (to_view @ original).normalized()
            point = axis.xy + (self.mouse - self.start) / radius
        else:
            # The first drag gives an unset direction unit length.
            axis = AXES[2]
            point = (self.mouse - self.screen) / radius

        if axis.xy.length * AIM_RADIUS >= AIM_MIN_RADIUS:
            # Turn about the view axis. Dragging past the tip mustn't flatten
            # the direction set in another view into the current view plane.
            angle = _snap_angle(context, event, _sweep(axis.xy, point))
            target = Matrix.Rotation(angle, 3, "Z") @ axis
        else:
            # End-on, the offset grip needs to tilt the axis out of the view line.
            depth = math.copysign(math.sqrt(max(0, 1 - point.length_squared)), axis.z)
            target = Vector((*point, depth)).normalized()
            if event.ctrl:
                rotation = axis.rotation_difference(target)
                rotation.angle = _snap_angle(context, event, rotation.angle)
                target = rotation @ axis

        # A force can encode strength in the length of its direction vector.
        direction = (to_view.inverted() @ target).normalized() * (original.length or 1)

        if isinstance(self.original, Emitter):
            aimed = self.original.aimed(direction)
            self.status = f"Tilt  {math.degrees(aimed.tilt):.1f}°    Planar  {math.degrees(aimed.planar):.1f}°"
            return aimed
        self.status = "Direction    " + "   ".join(f"{c:.3g}" for c in direction)
        return replace(self.original, direction=direction)

    def _size(self, context, event):
        # The box stays centered, so dragging one face changes the span twice as much.
        emitter = self.original
        i = self.size_axis
        axis = (self.world.to_3x3() @ AXES[i]).normalized()
        delta = self.inverse.to_3x3() @ self._delta(context, axis)

        size = emitter.size.copy()
        span = max(0, abs(size[i]) + 2 * delta[i])
        if event.ctrl:
            step = _grid_step(context, event)
            span = round(span / step) * step

        size[i] = math.copysign(span, size[i])
        self._readout(DIMENSIONS[i], span)
        return replace(emitter, size=size)


class TransformParticleWidget(bpy.types.Operator):
    """Move with G, aim or rotate with R, resize with S"""

    bl_idname = "view3d.mw_particle_transform"
    bl_label = "Transform Particle Widget"
    bl_options = {"UNDO", "INTERNAL", "BLOCKING"}

    @classmethod
    def poll(cls, context):
        return _drag is None and _widget_tree(context) is not None

    def invoke(self, context, event):
        global _drag
        tree = _widget_tree(context)
        widgets = _widgets(context, tree)
        mouse = _mouse(event)

        if event.type in TRANSFORM_KEYS:
            # Without an active widget, the key keeps its object transform.
            widget = _active_widget(widgets)
            if widget is None:
                return {"PASS_THROUGH"}
            handle = event.type
            refusal = _key_refusal(widget.shape, handle)
            if refusal:
                self.report({"INFO"}, refusal)
                return {"CANCELLED"}
        else:
            widget, handle = _pick(widgets, mouse)
            if widget is None:
                return {"PASS_THROUGH"}

        node = tree.nodes[widget.name]
        if handle == "SELECT":
            for other in tree.nodes:
                other.select = other == node
            tree.nodes.active = node
            redraw(context)
            return {"FINISHED"}

        try:
            _drag = Drag(context, node, widget, handle, mouse)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}

        context.window_manager.modal_handler_add(self)
        context.area.header_text_set(_drag.header(widget.name))
        return {"RUNNING_MODAL"}

    def _end(self, context):
        """End the gesture. Blender also calls this when it removes the modal handler itself."""
        global _drag
        _drag = None
        if context.area:
            context.area.header_text_set(None)
        redraw(context)

    def cancel(self, context):
        self._end(context)

    def modal(self, context, event):
        tree = _widget_tree(context)
        node = tree.nodes.active if tree else None
        if not _drag or not node or not _drag.matches(tree, node) or event.type in {"ESC", "RIGHTMOUSE"}:
            self._end(context)
            return {"CANCELLED"}

        # A key gesture confirms with a click, a handle drag when the button is released.
        confirm = event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS"
        confirm_event = "PRESS" if _drag.keyboard else "RELEASE"
        if event.type == "LEFTMOUSE" and event.value == confirm_event:
            confirm = True

        try:
            if confirm:
                _drag.write(context.active_object, node)
            elif event.type == "MOUSEMOVE" or event.value in {"PRESS", "RELEASE"}:
                _drag.update(context, event)

                # Like Blender's transforms, the header shows the value being changed.
                context.area.header_text_set(_drag.header(node.name))
                redraw(context)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            self._end(context)
            return {"CANCELLED"}

        if confirm:
            self._end(context)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class DeleteParticleWidget(bpy.types.Operator):
    """Delete the active particle effect node from the 3D View"""

    bl_idname = "view3d.mw_particle_delete"
    bl_label = "Delete Particle Widget"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _drag is None and _widget_tree(context) is not None

    def execute(self, context):
        tree = _widget_tree(context)
        widgets = _widgets(context, tree)

        # Without an active widget, X and Delete keep deleting objects.
        widget = _active_widget(widgets)
        if widget is None:
            return {"PASS_THROUGH"}

        node = tree.nodes[widget.name]
        if node.role == "Emitter":
            self.report({"INFO"}, "Emitter is required for a dynamic particle system")
            return {"CANCELLED"}

        # The widgets came from the chains just now, so the node is in one.
        graph.remove_effect(tree, node)
        redraw(context)
        return {"FINISHED"}


class ParticleGizmo(bpy.types.Gizmo):
    bl_idname = "VIEW3D_GT_mw_particle_widgets"
    __slots__ = ("widgets", "hover")

    def setup(self):
        self.widgets = []
        self.hover = None  # the (widget name, handle) under the mouse
        self.use_draw_modal = True
        self.target_set_operator(TransformParticleWidget.bl_idname)

    def draw(self, context):
        tree = _widget_tree(context)
        self.widgets = _widgets(context, tree) if tree else []
        _watch_transforms(context, tree.nodes.active if _active_widget(self.widgets) else None)

        # Every view of the pool shows the gesture. Hover shows only between gestures.
        drag = _drag if tree and _drag and _drag.tree == tree.as_pointer() else None
        hover = self.hover if self.is_highlight and not drag else None
        draw_widgets(context, self.widgets, drag, hover)

    def test_select(self, context, location):
        # Pick from the widgets drawn last, so the hit targets match the screen.
        widget, handle = _pick(self.widgets, Vector(location))
        hover = (widget.name, handle) if widget else None
        if hover != self.hover:
            self.hover = hover
            context.area.tag_redraw()
        return 0 if widget else -1


class ParticleWidgetGroup(bpy.types.GizmoGroup):
    bl_idname = "VIEW3D_GGT_mw_particle_widgets"
    bl_label = "Morrowind Particle Widgets"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return _widget_tree(context) is not None

    def setup(self, context):
        self.gizmos.new(ParticleGizmo.bl_idname)


classes = (TransformParticleWidget, DeleteParticleWidget, ParticleGizmo, ParticleWidgetGroup)
_register, _unregister = bpy.utils.register_classes_factory(classes)


def register():
    _register()
    for handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.load_pre):
        if _release_transforms not in handlers:
            handlers.append(_release_transforms)

    bpy.types.WindowManager.mw_particle_widgets = bpy.props.BoolProperty(
        name="Particle Widgets",
        description=(
            "Show forces, colliders and emitter bounds in the 3D View. "
            "Move with G, aim with R, resize with S or delete with X / Delete"
        ),
        default=True,
        options={"SKIP_SAVE"},
        update=lambda self, context: redraw(context),
    )

    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig:
        keymap = keyconfig.keymaps.new(name="Object Mode", space_type="EMPTY")
        for key in TRANSFORM_KEYS:
            item = keymap.keymap_items.new(TransformParticleWidget.bl_idname, key, "PRESS")
            _keymaps.append((keymap, item))
        for key in ("DEL", "X"):
            item = keymap.keymap_items.new(DeleteParticleWidget.bl_idname, key, "PRESS")
            _keymaps.append((keymap, item))


def unregister():
    global _drag
    _drag = None
    if bpy.app.timers.is_registered(_sync_transforms):
        bpy.app.timers.unregister(_sync_transforms)
    for handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.load_pre):
        if _release_transforms in handlers:
            handlers.remove(_release_transforms)

    _release_transforms()

    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    _unregister()
    stroke_batch.cache_clear()
    del bpy.types.WindowManager.mw_particle_widgets
