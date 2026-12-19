"""Blender UI for editing the authored particle tree and previewing the active pool."""

from functools import wraps

import blf
import bpy
import numpy as np
from mathutils import Vector

from . import diagnostics, graph, preview, runtime, simulation, widgets
from ..panels import particle_nodes as ui
from .shapes import fit_shape, shape_of
from ..properties.particle_properties import ParticleColliderProperties, ParticleModifierProperties

SIDEBAR_CATEGORY = "Morrowind"
_HAS_LINE_SEPARATOR = "type" in bpy.types.UILayout.bl_rna.functions["separator"].parameters


class MWParticleTree(bpy.types.NodeTree):
    bl_idname = graph.TREE
    bl_label = "Morrowind Particles"
    bl_icon = "PARTICLES"
    bl_use_group_interface = False

    @classmethod
    def get_from_context(cls, context):
        ob = graph.particle_object(context)
        if ob is None:
            return None, None, None
        tree = ob.mw.particle_tree
        if tree is None or tree.bl_idname != graph.TREE:
            return None, None, None

        # A duplicated object initially shares its tree. Opening the editor makes
        # a local copy before Blender's native node operators can edit it. A linked
        # object can't take a copy, so it shows its library tree instead.
        if graph.needs_copy(tree) and graph.is_editable(ob):
            return None, None, None
        return tree, ob, ob


def shows_tree(space, ob):
    """Whether a node editor space shows the particle tree of `ob`."""
    tree = ob.mw.particle_tree
    return tree is not None and space.node_tree == tree


class MWParticleNode(bpy.types.Node):
    bl_idname = graph.NODE
    bl_label = "Morrowind Particles"
    bl_icon = "PARTICLES"
    bl_width_default = 226

    role: bpy.props.StringProperty()
    modifier: bpy.props.PointerProperty(type=ParticleModifierProperties)
    collider: bpy.props.PointerProperty(type=ParticleColliderProperties)
    show_playback: bpy.props.BoolProperty(
        name="Playback",
        description="Show the controller cycle, frequency and phase",
        default=True,
        options=set(),
    )
    show_timing_advanced: bpy.props.BoolProperty(
        name="Advanced",
        description="Show clock startup, rewind and static bound settings",
        options=set(),
    )
    show_emission: bpy.props.BoolProperty(
        name="Emission",
        description="Show when particles are born and how many appear per second",
        default=True,
        options=set(),
    )
    show_lifetime: bpy.props.BoolProperty(
        name="Lifetime",
        description="Show the lifespan and its random variation in frames",
        options=set(),
    )
    show_appearance: bpy.props.BoolProperty(
        name="Appearance",
        description="Show the size, color and normal of new particles",
        options=set(),
    )
    show_spawn_settings: bpy.props.BoolProperty(
        name="Spawn on Death",
        description="Show how dying particles produce new particles",
        options=set(),
    )
    show_plane_fields: bpy.props.BoolProperty(
        name="NIF Fields",
        description="Show the raw NIF plane fields below the computed hit center and spans",
        options=set(),
    )

    # Artist-facing dimensions are the actual hit spans. Keep these computed
    # views on the node so the fingerprint only sees the serialized fields.
    def _plane(self):
        if self.role != "colliders" or self.collider.collider_type != "NiPlanarCollider":
            return None
        try:
            plane = shape_of(self.collider)
            return plane, plane.frame()
        except ValueError:
            return None

    def plane_frame(self):
        """Return a plane collider's hit center and half edges, or None for an invalid plane or any other node."""
        if result := self._plane():
            _, frame = result
            return frame

    def _center(self):
        if frame := self.plane_frame():
            center, _, _ = frame
            return tuple(center)
        return (0, 0, 0)

    def _move(self, value):
        if result := self._plane():
            plane, (center, _, _) = result
            plane.moved(Vector(value) - center).write(self.collider)

    def _spans(self):
        if frame := self.plane_frame():
            _, u, v = frame
            return (2 * u.length, 2 * v.length)
        return (0, 0)

    def _resize(self, value):
        if result := self._plane():
            plane, (_, u, v) = result
            plane.scaled(value[0] / (2 * u.length), value[1] / (2 * v.length)).write(self.collider)

    plane_center: bpy.props.FloatVectorProperty(
        name="Center",
        description=(
            "Center of the hit area in particle local space. Moving this center updates NIF Position and Distance together"
        ),
        subtype="TRANSLATION",
        get=_center,
        set=_move,
    )
    plane_spans: bpy.props.FloatVectorProperty(
        name="Span",
        description=(
            "Actual full hit width and height in scene units. "
            "For perpendicular unit axes in the plane, each span is about 1.414 times the raw NIF value"
        ),
        size=2,
        unit="LENGTH",
        min=1e-6,
        get=_spans,
        set=_resize,
    )

    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == graph.TREE

    def draw_buttons(self, context, layout):
        ob = graph.particle_object(context)
        if ob is None or self.id_data != ob.mw.particle_tree:
            layout.label(text="Select the particle system", icon="INFO")
            return
        particles = ob.mw.particles
        if self.role == "Emitter":
            ui.draw_emitter(layout, particles)
        elif self.role == "Timing":
            ui.draw_timing(layout, self, particles, context.scene)
        elif self.role == "Particles":
            ui.draw_particles(layout, self, ob)
        elif self.role == "modifiers":
            ui.draw_modifier(layout, self, ob)
        elif self.role == "colliders":
            ui.draw_collider(layout, self)


class ParticleFitCollider(bpy.types.Operator):
    """Fit once to a mesh at this frame. The target stays independent of the particle system"""

    bl_idname = "node.mw_particle_fit_collider"
    bl_label = "Fit to Object"
    bl_options = {"UNDO"}

    node_name: bpy.props.StringProperty(options={"HIDDEN"})
    target: bpy.props.StringProperty(
        name="Mesh",
        description="Mesh object to measure at the current frame",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None and context.mode == "OBJECT"

    def invoke(self, context, event):
        targets = [ob for ob in context.selected_objects if ob != context.active_object and ob.type == "MESH"]
        if len(targets) == 1:
            self.target = targets[0].name
        return context.window_manager.invoke_props_dialog(self, width=355)

    def _collider_node(self, ob):
        tree = ob.mw.particle_tree if ob else None
        if tree is None or tree.bl_idname != graph.TREE or graph.needs_copy(tree):
            return None
        node = tree.nodes.get(self.node_name)
        return node if getattr(node, "role", None) == "colliders" else None

    def draw(self, context):
        self.layout.prop_search(self, "target", context.scene, "objects")
        node = self._collider_node(graph.editable_particle(context))
        if node is None:
            self.layout.label(text="Choose a local collider", icon="ERROR")
            return
        if node.collider.collider_type == "NiPlanarCollider":
            self.layout.label(text="Use the mesh's local XY plane at mid-depth")
        else:
            self.layout.label(text="Enclose the mesh around its bounds center")
        self.layout.label(text="Uses the current frame. No live link is created.", icon="INFO")

    def execute(self, context):
        ob = graph.editable_particle(context)
        target = context.scene.objects.get(self.target)
        if target is None or target == ob or target.type != "MESH":
            self.report({"WARNING"}, "Choose a different mesh to fit")
            return {"CANCELLED"}
        node = self._collider_node(ob)
        if node is None:
            self.report({"WARNING"}, "Open the particle editor and choose a local collider")
            return {"CANCELLED"}

        depsgraph = context.evaluated_depsgraph_get()
        evaluated = target.evaluated_get(depsgraph)
        vertices = np.empty((len(evaluated.data.vertices), 3), dtype=np.float32)
        evaluated.data.vertices.foreach_get("co", vertices.ravel())
        try:
            # Collider fields use the pool's local space.
            relative = widgets.pool_world(ob).inverted() @ evaluated.matrix_world
            shape = fit_shape(node.collider.collider_type, vertices, relative)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        shape.write(node.collider)
        widgets.redraw(context)
        return {"FINISHED"}


class ParticleAddTiming(bpy.types.Operator):
    """Connect custom playback settings. Disconnect Timing to use the scene range and default playback"""

    bl_idname = "node.mw_particle_add_timing"
    bl_label = "Add Timing"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        return ob is not None and ob.mw.particles.controller_present and not graph.timing_connected(ob.mw.particle_tree)

    def execute(self, context):
        try:
            tree = graph.ensure_tree(graph.particle_object(context))
            node = graph.connect_timing(tree)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for other in tree.nodes:
            other.select = other == node
        tree.nodes.active = node
        if context.area and context.area.ui_type == graph.TREE:
            request_frame()
        return {"FINISHED"}


class ParticleRepairController(bpy.types.Operator):
    """Restore missing controller nodes and their inputs, leaving all effects and their order alone"""

    bl_idname = "node.mw_particle_repair_controller"
    bl_label = "Repair Controller"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        ob = graph.editable_particle(context)
        return ob is not None and ob.mw.particle_tree is not None

    def execute(self, context):
        ob = graph.particle_object(context)
        try:
            graph.repair_controller(graph.ensure_tree(ob), dynamic=ob.mw.particles.controller_present)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


def editor_area(screen):
    return next((area for area in screen.areas if area.ui_type == graph.TREE), None)


def open_area(context):
    """Return the particle editor area, creating it if needed.

    A new editor splits the largest 3D view along its longer side, or else replaces the current area.
    """
    area = editor_area(context.screen)
    if area is not None:
        return area

    screen = context.screen
    views = [area for area in screen.areas if area.type == "VIEW_3D"]
    if views and not screen.show_fullscreen:
        view = max(views, key=lambda area: area.width * area.height)
        before = {area.as_pointer() for area in screen.areas}
        direction = "VERTICAL" if view.width > 1.6 * view.height else "HORIZONTAL"

        # Blender returns the operator status. Find the new area by comparing
        # the screen before and after the split.
        with context.temp_override(area=view):
            if bpy.ops.screen.area_split.poll():
                bpy.ops.screen.area_split(direction=direction, factor=0.48)
        area = next((area for area in screen.areas if area.as_pointer() not in before), None)

    if area is None:
        area = context.area
    area.ui_type = graph.TREE
    return area


class _RetryTimer:
    """Retry a draw-dependent operation until ready or the editor closes."""

    def __init__(self, step, interval, attempts):
        self.step = step
        self.interval = interval
        self.attempts = attempts
        self.remaining = 0

    def schedule(self):
        self.remaining = self.attempts
        if not bpy.app.timers.is_registered(self):
            bpy.app.timers.register(self, first_interval=self.interval)

    def cancel(self):
        if bpy.app.timers.is_registered(self):
            bpy.app.timers.unregister(self)
        self.remaining = 0

    def __call__(self):
        screen = bpy.context.screen
        area = editor_area(screen) if screen else None
        self.remaining -= 1
        if area and not self.step(area) and self.remaining:
            return self.interval
        return None


def _try_frame_nodes(area):
    context = bpy.context
    if area.spaces.active.node_tree is None:
        return True
    nodes = area.spaces.active.node_tree.nodes
    if not nodes:
        return True

    # Blender knows the size of each node only after the first draw.
    # A hidden editor may never draw.
    if any(not node.dimensions.x for node in nodes):
        return False

    region = next((region for region in area.regions if region.type == "WINDOW"), None)
    if not region or region.width <= 0 or region.height <= 0:
        return False

    with context.temp_override(area=area, region=region):
        if not bpy.ops.node.view_all.poll():
            return True
        bpy.ops.node.view_all()

        # View All adds a large margin on short canvases. Keep room for the
        # sockets and use the rest for readable controls at up to normal size.
        scale = context.preferences.system.ui_scale or 1.0
        left = min(node.location.x * scale for node in nodes)
        right = max(node.location.x * scale + node.dimensions.x for node in nodes)
        top = max(node.location.y * scale for node in nodes)
        bottom = min(node.location.y * scale - node.dimensions.y for node in nodes)
        margin = 50 * scale
        fit_width = region.width / (right - left + margin)
        fit_height = region.height / (top - bottom + margin)
        zoom = min(1, fit_width, fit_height)

        view_left, _ = region.view2d.region_to_view(0, 0)
        view_right, _ = region.view2d.region_to_view(region.width, 0)
        if view_right <= view_left:
            return False
        current = region.width / (view_right - view_left)

        # Zoom moves both view edges by a fraction of the span. Blender uses
        # the old span for zooming in and the new span for zooming out.
        factor = (zoom - current) / (2 * max(zoom, current))
        bpy.ops.view2d.zoom_in(zoomfacx=factor, zoomfacy=factor)
    return True


def _ui_region(area):
    return next((region for region in area.regions if region.type == "UI"), None)


def _try_focus_sidebar(area):
    """Return False while a later attempt could still focus the Morrowind tab.

    True means the tab is active, or the area has no sidebar tabs to switch.
    """
    region = _ui_region(area)
    if region is None or not hasattr(region, "active_panel_category"):
        return True

    try:
        region.active_panel_category = SIDEBAR_CATEGORY
    except (AttributeError, TypeError):
        return False
    return region.active_panel_category == SIDEBAR_CATEGORY


_frame_timer = _RetryTimer(_try_frame_nodes, interval=0.1, attempts=10)
_focus_timer = _RetryTimer(_try_focus_sidebar, interval=0.05, attempts=6)


def request_frame():
    _frame_timer.schedule()


def focus_sidebar(area):
    """Focus the Morrowind sidebar tab once Blender has built the region's category list."""
    if not _try_focus_sidebar(area):
        _focus_timer.schedule()


class ParticleEditor(bpy.types.Operator):
    """Show the active particle system in a node editor alongside the 3D view"""

    bl_idname = "object.mw_particle_editor"
    bl_label = "Open Particle Editor"

    show_issues: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return graph.editable_particle(context) is not None and context.area is not None

    def execute(self, context):
        ob = graph.particle_object(context)
        try:
            tree = graph.ensure_tree(ob)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        area = open_area(context)
        space = area.spaces.active
        space.pin = False
        space.node_tree = tree
        space.show_region_ui = self.show_issues
        space.show_region_toolbar = False

        if self.show_issues:
            focus_sidebar(area)
        area.tag_redraw()
        request_frame()
        return {"FINISHED"}


class ParticleShowDiagnostics(bpy.types.Operator):
    """Open the particle editor sidebar to view diagnostic details and fixes"""

    bl_idname = "node.mw_particle_show_diagnostics"
    bl_label = "Particle Diagnostics"

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.type == "NODE_EDITOR" and space.tree_type == graph.TREE

    def execute(self, context):
        space = context.space_data
        if space.show_region_ui:
            current = getattr(_ui_region(context.area), "active_panel_category", None)

            # Before the first draw Blender may expose a category it cannot switch yet.
            if current not in (None, SIDEBAR_CATEGORY) and _try_focus_sidebar(context.area):
                return {"FINISHED"}
            space.show_region_ui = False
            _focus_timer.cancel()
        else:
            space.show_region_ui = True
            focus_sidebar(context.area)
        return {"FINISHED"}


def _wrap_lines(text, width):
    """Wrap `text` to `width` pixels of the UI font, which `blf` must already be sized to."""
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if blf.dimensions(0, candidate)[0] <= width:
            line = candidate
            continue
        if line:
            lines.append(line)

        # Object names can be longer than a line. Split them by measured width too.
        while len(word) > 1 and blf.dimensions(0, word)[0] > width:
            lower, upper = 1, len(word)
            while lower < upper:
                middle = (lower + upper + 1) // 2
                if blf.dimensions(0, word[:middle])[0] <= width:
                    lower = middle
                else:
                    upper = middle - 1
            lines.append(word[:lower])
            word = word[lower:]
        line = word
    return [*lines, line] if line else lines or [text]


def _draw_wrapped(layout, text, width, icon="NONE"):
    lines = _wrap_lines(text, width)
    column = layout.column(align=True)
    for index, line in enumerate(lines):
        column.label(text=line, icon=icon if index == 0 else "BLANK1")


class MWParticleDiagnosticsPanel(bpy.types.Panel):
    bl_idname = "NODE_PT_mw_particle_diagnostics"
    bl_label = "Diagnostics"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = SIDEBAR_CATEGORY

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.tree_type == graph.TREE

    def draw(self, context):
        layout = self.layout
        ob = graph.particle_object(context)
        if ob is None:
            layout.label(text="Select a Morrowind particle system", icon="PARTICLES")
            return
        items = diagnostics.collect(ob)
        if not items:
            layout.label(text="No issues found", icon="CHECKMARK")
            return

        # Labels don't wrap themselves, so measure the text in the UI font. Without a region,
        # as in background tests, assume a default-width sidebar.
        region = getattr(context, "region", None)
        scale = context.preferences.system.ui_scale or 1.0
        blf.size(0, context.preferences.ui_styles[0].widget.points * scale)

        # Panel and box padding, the icon and the category tabs, measured on 5.2 at 100% scale.
        width = max(1.0, (region.width if region else 260) - 100 * scale)

        # Ignore Import Problems clears all retained messages in one action.
        # Other repairs belong next to the individual problem they fix.
        import_items = [item for item in items if item.action == "clear_import"]
        other_items = [item for item in items if item.action != "clear_import"]

        if import_items:
            box = layout.box()
            for item in import_items:
                _draw_wrapped(box, item.message, width, icon="ERROR")
            box.operator("object.mw_particle_clear_import_problem", icon="X")

        for item in other_items:
            box = layout.box()
            icon = "ERROR" if item.severity == "ERROR" else "INFO"
            _draw_wrapped(box, item.message, width, icon=icon)

            if item.action == "repair_controller":
                box.operator(ParticleRepairController.bl_idname, icon="TOOL_SETTINGS")
            elif item.action == "assign_emitter":
                row = box.row(align=True)
                row.prop(ob.mw.particles, "emitter", text="")
                row.operator("object.mw_particle_create_emitter", text="", icon="ADD")
            elif item.action == "mark_animated":
                roots = simulation.animation_roots(ob)
                label = f"Mark '{roots[0].name}' Animated" if roots else "Mark Ancestor Animated"
                box.operator("object.mw_particle_mark_animated", text=label, icon="CHECKMARK")


# Playback is scene-wide. The timer only watches the active editor for repairs
# and changes to the display while the timeline is paused.
_SAMPLE_INTERVAL = 0.075
_EXPENSIVE_SAMPLE_INTERVAL = 0.25


def _ensure_timer():
    if not bpy.app.timers.is_registered(preview_tick):
        bpy.app.timers.register(preview_tick, first_interval=_SAMPLE_INTERVAL)


def preview_tick():
    context = bpy.context
    wm = context.window_manager
    if wm.is_interface_locked or bpy.app.is_job_running("RENDER") or any(w.screen.is_scrubbing for w in wm.windows):
        return _EXPENSIVE_SAMPLE_INTERVAL

    # The editor can stay open in a separate window while the artist works in the viewport.
    interval = None  # Returning None stops the timer once the last editor closes.
    for window in wm.windows:
        area = editor_area(window.screen)
        if area is None:
            continue
        if interval is None:
            interval = _SAMPLE_INTERVAL

        with context.temp_override(window=window, area=area):
            ob = graph.editable_particle(context)
            if ob is None or preview.is_baked(ob) or not shows_tree(area.spaces.active, ob):
                continue

            if context.mode != "OBJECT":
                if runtime.running(ob):
                    runtime.stop(ob)
                continue

            runtime.refresh(ob)
            if ob.mw.particles.controller_type == "NiBSPArrayController" or not runtime.running(ob):
                interval = _EXPENSIVE_SAMPLE_INTERVAL
    return interval


def _draw_controls(row, context):
    space = context.space_data
    ob = graph.particle_object(context)
    if ob is None:
        row.label(text="Select a Morrowind particle system", icon="PARTICLES")
        return
    if not shows_tree(space, ob):
        row.operator(ParticleEditor.bl_idname, text=f"Edit {ob.name}", icon="PARTICLES")
        return

    # Observe only while the editor is in use. Property callbacks would also fire
    # during import, before the emitter and source attributes have been resolved.
    if preview.SUPPORTED:
        _ensure_timer()
    ui.draw_preview_controls(row, ob, compact=True)
    items = diagnostics.collect(ob)
    text, icon, has_errors = diagnostics.summary(items)
    if text:
        alert = row.row()
        alert.alert = has_errors
        alert.operator(ParticleShowDiagnostics.bl_idname, text=text, icon=icon)

    view = row.row(align=True)
    if preview.SUPPORTED:
        ui.draw_preview_camera(view, compact=True)
    view.prop(context.window_manager, "mw_particle_widgets", text="", icon="GIZMO", toggle=True)


class _ParticleHeader:
    """Let callbacks following the native header use the original layout."""

    def __init__(self, header, context):
        self.header = header
        self.particle_layout = _HeaderLayout(header.layout, context)

    @property
    def layout(self):
        return self.header.layout if self.particle_layout.inserted else self.particle_layout

    def __getattr__(self, name):
        return getattr(self.header, name)


class _HeaderLayout:
    """Insert particle controls at the spacer after Blender's tree selector and pin."""

    def __init__(self, layout, context):
        self.layout = layout
        self.context = context
        self.has_tree_selector = False
        self.inserted = False

    def __getattr__(self, name):
        return getattr(self.layout, name)

    def template_ID(self, data, property, **kwargs):
        self.layout.template_ID(data, property, **kwargs)
        self.has_tree_selector = property == "node_tree"

    def separator_spacer(self):
        self.layout.separator_spacer()
        if self.has_tree_selector and not self.inserted:
            self.inserted = True
            _draw_controls(self.layout.row(), self.context)
            if _HAS_LINE_SEPARATOR:
                self.layout.separator(type="LINE")
            else:
                self.layout.separator()


_installed_header = None


def _header_draw(draw):
    # append() comes after the entire header. Keep Blender's draw chain intact,
    # including other add-ons' callbacks, and intercept just the particle layout.
    @wraps(draw)
    def draw_header(self, context):
        if draw_header is not _installed_header or context.space_data.tree_type != graph.TREE:
            return draw(self, context)
        header = _ParticleHeader(self, context)
        draw(header, context)
        if not header.particle_layout.inserted:
            _draw_controls(self.layout.row(), context)

    return draw_header


def draw_add_menu(self, context):
    space = context.space_data
    if space.tree_type != graph.TREE:
        return
    ob = graph.particle_object(context)
    if ob is None or not ob.mw.particles.controller_present or not shows_tree(space, ob):
        return
    layout = self.layout
    if ParticleAddTiming.poll(context):
        label = "Reconnect Timing" if graph.nodes_of(ob.mw.particle_tree, "Timing") else "Timing"
        layout.operator(ParticleAddTiming.bl_idname, text=label, icon="TIME")
    layout.operator_menu_enum("object.mw_particle_modifier_add", "modifier_type", text="Modifier", icon="ADD")
    layout.operator_menu_enum("object.mw_particle_collider_add", "collider_type", text="Collider", icon="ADD")


classes = (
    MWParticleTree,
    MWParticleNode,
    MWParticleDiagnosticsPanel,
    ParticleEditor,
    ParticleShowDiagnostics,
    ParticleAddTiming,
    ParticleRepairController,
    ParticleFitCollider,
)
_register, _unregister = bpy.utils.register_classes_factory(classes)


def register():
    global _installed_header
    _register()
    header = bpy.types.NODE_HT_header

    # Initialize Blender's append/prepend list first so @wraps shares it.
    header._dyn_ui_initialize()
    header.draw = _installed_header = _header_draw(header.draw)
    bpy.types.NODE_MT_add.append(draw_add_menu)


def unregister():
    global _installed_header
    _frame_timer.cancel()
    _focus_timer.cancel()
    if bpy.app.timers.is_registered(preview_tick):
        bpy.app.timers.unregister(preview_tick)
    bpy.types.NODE_MT_add.remove(draw_add_menu)
    header = bpy.types.NODE_HT_header

    # If another add-on wrapped us, leave its draw intact and pass through.
    if header.draw is _installed_header:
        header.draw = _installed_header.__wrapped__
    _installed_header = None
    _unregister()
