import math

import bpy

from .flags import flag_bit, flag_field


# The node editor's Add menu lists the effects in this order. Blender saves each item's number
# rather than its identifier or position, so never renumber an item.
MODIFIER_TYPES = [
    ("NiGravity", "Gravity", "Continuous planar or spherical force", 1),
    ("NiParticleGrowFade", "Grow / Fade", "Grows particles after birth and shrinks them before death", 0),
    ("NiParticleColorModifier", "Color", "Color ramp over the particle lifetime", 3),
    ("NiParticleBomb", "Bomb", "Timed spherical, cylindrical, or planar impulse", 4),
]
COLLIDER_TYPES = [
    ("NiPlanarCollider", "Plane", "Plane collider limited to its width and height", 0),
    ("NiSphericalCollider", "Sphere", "Spherical collider", 1),
]

# The identifiers are the es3 enum names, and the numbers are the NIF values, which saved files store.
FORCE_TYPES = [
    ("FORCE_PLANAR", "Planar", "Uniform direction", 0),
    ("FORCE_SPHERICAL", "Spherical", "Radial force", 1),
]
DECAY_TYPES = [
    ("NONE", "None", "No decay", 0),
    ("LINEAR", "Linear", "Linear decay", 1),
    ("EXPONENTIAL", "Exponential", "Exponential decay", 2),
]
SYMMETRY_TYPES = [
    ("SPHERICAL", "Spherical", "Spherical symmetry", 0),
    ("CYLINDRICAL", "Cylindrical", "Cylindrical symmetry", 1),
    ("PLANAR", "Planar", "Planar symmetry", 2),
]


def _simulation_edit(self, _context):
    from ..particles import initial

    initial.property_changed(self.id_data)


def _finite_edit(field):
    # RNA enforces the hard minimum, but NaN can pass through a Python assignment.
    def update(self, context):
        if not math.isfinite(getattr(self, field)):
            setattr(self, field, self.bl_rna.properties[field].default)
        else:
            _simulation_edit(self, context)

    return update


def _lifetime_changed(self, context):
    if not math.isfinite(self.lifespan) or self.lifespan <= 0:
        self.lifespan = 1.0
    elif not math.isfinite(self.lifespan_variation):
        self.lifespan_variation = 0.0
    elif abs(self.lifespan_variation) >= 2 * self.lifespan * (1 - 2**-23):
        # Within one float32 epsilon, converting to seconds can round half the spread
        # up to the base lifetime. Leave enough room to survive a round trip.
        self.lifespan_variation = math.copysign(2 * self.lifespan * (1 - 1e-6), self.lifespan_variation)
    else:
        _simulation_edit(self, context)


class ParticleColorKeyProperties(bpy.types.PropertyGroup):
    time: bpy.props.FloatProperty(
        name="Age",
        update=_simulation_edit,
        description=(
            "Fraction of lifespan, from 0 at birth to 1 at death. "
            "Each key needs a higher age than the previous key"
        ),
    )
    color: bpy.props.FloatVectorProperty(
        name="Color",
        update=_simulation_edit,
        size=4,
        subtype="COLOR",
        soft_min=0.0,
        soft_max=1.0,
        description="RGBA color and alpha at this age, blended linearly between keys. Overwrites Initial Color",
    )


class ParticleModifierProperties(bpy.types.PropertyGroup):
    modifier_type: bpy.props.EnumProperty(name="Type", items=MODIFIER_TYPES)
    grow_time: bpy.props.FloatProperty(
        name="Grow (frames)",
        update=_simulation_edit,
        step=100,
        description=(
            "Frames after birth for generation 0 particles to scale up to full size. "
            "When Grow and Fade overlap, the smaller scale wins"
        ),
    )
    fade_time: bpy.props.FloatProperty(
        name="Fade (frames)",
        update=_simulation_edit,
        step=100,
        description="Frames spent shrinking before death. Only the final generation set by Generations shrinks",
    )
    position: bpy.props.FloatVectorProperty(
        name="Position",
        update=_simulation_edit,
        size=3,
        subtype="TRANSLATION",
        description="Effect origin in particle local space. Planar Gravity ignores Position when Decay is zero",
    )
    direction: bpy.props.FloatVectorProperty(
        name="Direction",
        update=_simulation_edit,
        size=3,
        subtype="XYZ",
        description=(
            "Effect direction or axis in particle local space. "
            "Morrowind does not normalize this vector, and Spherical mode ignores it"
        ),
    )
    strength: bpy.props.FloatProperty(
        name="Strength",
        update=_simulation_edit,
        description=(
            "Acceleration in scene units per second squared, multiplied by Morrowind's 1.6 gravity factor. "
            "Negative values reverse the force"
        ),
    )
    force_type: bpy.props.EnumProperty(
        name="Force Type",
        update=_simulation_edit,
        items=FORCE_TYPES,
        description=(
            "Planar pushes along Direction. "
            "Spherical pulls toward Position, or pushes away when Strength is negative"
        ),
    )
    gravity_decay: bpy.props.FloatProperty(
        name="Decay",
        update=_simulation_edit,
        description=(
            "Exponential falloff per scene unit from Position, or from the plane in Planar mode. "
            "Zero disables falloff"
        ),
    )
    bomb_decay: bpy.props.FloatProperty(
        name="Cutoff",
        min=0.0,
        update=_finite_edit("bomb_decay"),
        subtype="DISTANCE",
        description=(
            "Linear and Exponential decay limit the impulse to this radius. "
            "Zero disables the bomb in preview and omits it from export. "
            "Decay Type None ignores this limit"
        ),
    )
    color_keys: bpy.props.CollectionProperty(type=ParticleColorKeyProperties)
    duration: bpy.props.FloatProperty(
        name="Duration (frames)",
        update=_simulation_edit,
        step=100,
        description="Bomb impulse duration in frames after Start Frame, converted to seconds at the scene frame rate",
    )
    start_time: bpy.props.FloatProperty(
        name="Start Frame",
        update=_simulation_edit,
        step=100,
        description="Controller frame when the bomb impulse starts, converted to seconds at the scene frame rate",
    )
    delta_v: bpy.props.FloatProperty(
        name="Delta Velocity",
        update=_simulation_edit,
        description=(
            "Acceleration while active, in scene units per second squared. "
            "Positive values push outward and negative values pull inward. "
            "Use zero with a valid cutoff to keep an inactive bomb available to MWSE Lua"
        ),
    )
    decay_type: bpy.props.EnumProperty(
        name="Decay Type",
        update=_simulation_edit,
        items=DECAY_TYPES,
        description=(
            "Distance falloff up to Cutoff. "
            "Linear and Exponential both stop sharply outside the spherical Cutoff radius"
        ),
    )
    symmetry_type: bpy.props.EnumProperty(
        name="Symmetry",
        update=_simulation_edit,
        items=SYMMETRY_TYPES,
        description=(
            "Impulse direction away from Position. "
            "Spherical pushes from a point, Cylindrical from the Direction axis, and Planar from a plane"
        ),
    )


class ParticleColliderProperties(bpy.types.PropertyGroup):
    collider_type: bpy.props.EnumProperty(name="Type", items=COLLIDER_TYPES)
    bounce: bpy.props.FloatProperty(
        name="Bounce",
        min=0.0,
        update=_finite_edit("bounce"),
        description=(
            "Multiplier on the full reflected velocity, damping sliding speed too. "
            "Zero stops particles, 1 keeps full speed and values above 1 accelerate them"
        ),
    )
    position: bpy.props.FloatVectorProperty(
        name="Position",
        update=_simulation_edit,
        size=3,
        subtype="TRANSLATION",
        description=(
            "Collider origin in particle local space. "
            "On a plane, sets the extent origin without moving the surface set by Distance"
        ),
    )
    width: bpy.props.FloatProperty(
        name="Width",
        min=1e-6,
        default=1.0,
        precision=6,
        update=_finite_edit("width"),
        subtype="DISTANCE",
        description=(
            "Raw NIF extent parameter along X Axis. "
            "For perpendicular unit axes in the plane, hit width is about 1.414 times this value"
        ),
    )
    height: bpy.props.FloatProperty(
        name="Height",
        min=1e-6,
        default=1.0,
        precision=6,
        update=_finite_edit("height"),
        subtype="DISTANCE",
        description=(
            "Raw NIF extent parameter along Y Axis. "
            "For perpendicular unit axes in the plane, hit height is about 1.414 times this value"
        ),
    )
    x_axis: bpy.props.FloatVectorProperty(
        name="X Axis",
        update=_simulation_edit,
        size=3,
        subtype="XYZ",
        description="Plane width direction in particle local space. Must be nonzero, and non-unit length scales hit width",
    )
    y_axis: bpy.props.FloatVectorProperty(
        name="Y Axis",
        update=_simulation_edit,
        size=3,
        subtype="XYZ",
        description="Plane height direction in particle local space. Must be nonzero, and non-unit length scales hit height",
    )
    normal: bpy.props.FloatVectorProperty(
        name="Normal",
        update=_simulation_edit,
        size=3,
        subtype="XYZ",
        description=(
            "Plane normal in particle local space. "
            "Collisions work from both sides, and reflection expects unit length"
        ),
    )
    distance: bpy.props.FloatProperty(
        name="Distance",
        update=_simulation_edit,
        subtype="DISTANCE",
        description=(
            "Plane constant where dot(Normal, point) equals Distance. "
            "With a unit normal, sets the signed offset from the particle origin"
        ),
    )
    radius: bpy.props.FloatProperty(
        name="Radius",
        min=1e-6,
        default=1.0,
        precision=6,
        update=_finite_edit("radius"),
        subtype="DISTANCE",
        description=(
            "Sphere radius in scene units. "
            "Particles outside bounce off the outer shell, and particles inside bounce off the inner wall"
        ),
    )


def _clear_emitter_problem(self, _context):
    if self.emitter is not None and self.emitter_problem:
        self.emitter_problem = ""
    _simulation_edit(self, _context)


def _start_frame_changed(self, context):
    if self.stop_time < self.start_time:
        self.stop_time = self.start_time
    else:
        _simulation_edit(self, context)


def _stop_frame_changed(self, context):
    if self.start_time > self.stop_time:
        self.start_time = self.stop_time
    else:
        _simulation_edit(self, context)


def _init_manual_range(self, context):
    # Start the first manual edit at the displayed frames. Keep imported or previously edited ranges.
    if not self.use_scene_range and not (self.is_property_set("start_time") or self.is_property_set("stop_time")):
        self.start_time = context.scene.frame_start
        self.stop_time = context.scene.frame_end
    _simulation_edit(self, context)


def _sprite_distance(key, name, description):
    # A default property edited in Blender's UI tags the entire object geometry for reevaluation.
    # Keep the existing ID property and let the preview read it on the next display update.
    def get(self):
        return self.get(key, 0.0)

    def set_value(self, value):
        self[key] = value

    return bpy.props.FloatProperty(name=name, subtype="DISTANCE", description=description, get=get, set=set_value)


class ParticleSystemProperties(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(name="Particles", default=False)
    geometry_type: bpy.props.StringProperty(
        name="Geometry Type",
        description="Retained NIF particle geometry class exported for this object",
    )
    controller_present: bpy.props.BoolProperty(name="Controller Present", default=True)
    controller_type: bpy.props.StringProperty(
        name="Controller Type",
        description="Retained NIF particle controller class, or blank for a static pool",
    )
    num_particles: bpy.props.IntProperty(
        name="NIF Triangle Count",
        min=0,
        max=65535,
        description="Inherited geometry field preserved on export. The number of vertices sets particle capacity",
    )
    num_active: bpy.props.IntProperty(
        name="Controller Active Count",
        min=0,
        description=(
            "Active particle count saved on the controller. "
            "Overwrites the geometry count when Morrowind loads the file"
        ),
    )
    data_num_active: bpy.props.IntProperty(
        name="Geometry Active Count",
        min=0,
        description="Active particle count saved on the geometry, used for static pools",
    )
    particle_record_count: bpy.props.IntProperty(
        name="Particle Record Count",
        min=0,
        description="Per-particle state records saved on the controller, matching pool capacity",
    )
    particle_radius: _sprite_distance(
        "particle_radius",
        "Particle Radius",
        "Base sprite half-size in scene units for a static pool, multiplied by each particle's size. "
        "Active controllers overwrite this value with Initial Size",
    )
    has_sizes: bpy.props.BoolProperty(
        name="Sizes Present",
        description="Write the per-particle size array on NIF export",
    )
    import_problem: bpy.props.StringProperty(name="Import Problem")
    emitter_problem: bpy.props.StringProperty(name="Emitter Problem")
    preview_problem: bpy.props.StringProperty(name="Preview Problem")
    controller_flags: bpy.props.IntProperty(
        name="Controller Flags",
        update=_simulation_edit,
        min=0,
        max=65535,
        default=8,
        description="Raw particle controller flags. The Timing and Emitter nodes edit bits of this value",
    )
    flag_active: flag_bit(
        0x0008,
        "Active",
        "Run the particle simulation during playback",
        field="controller_flags",
        default=True,
    )
    flag_cycle: flag_field(
        0x0006,
        1,
        "Cycle",
        "How the controller plays through its frame range",
        [
            ("LOOP", "Loop", "Return to the start after reaching the end", 0),
            ("REVERSE", "Reverse", "Play forward and backward in turn", 1),
            ("CLAMP", "Clamp", "Hold the controller clock at the end of the range", 2),
        ],
        field="controller_flags",
        aliases={3: 2},
    )
    flag_start_zero: flag_bit(
        0x0001,
        "Start Clock at Zero",
        "Ignore elapsed scene time on the first update. Phase still applies",
        field="controller_flags",
    )
    flag_array_emission: flag_field(
        0x0030,
        4,
        "Emit From",
        "Where the array controller places new particles",
        [
            ("NODES", "Node Segments", "Emit along segments between nodes and their parents", 0),
            ("VERTICES", "Vertices", "Emit from the vertices of meshes under the emitter", 1),
        ],
        field="controller_flags",
        aliases={2: 0, 3: 0},
    )
    frequency: bpy.props.FloatProperty(
        name="Frequency",
        default=1.0,
        update=_simulation_edit,
        description="Controller playback speed multiplier",
    )
    phase: bpy.props.FloatProperty(
        name="Phase (frames)",
        update=_simulation_edit,
        step=100,
        description=(
            "Starting clock offset in frames. "
            "The preview always uses this phase. In game, animated roots randomize the phase "
            "unless Not Random is set or the controller clamps"
        ),
    )
    use_scene_range: bpy.props.BoolProperty(
        name="Use Scene Range",
        description=(
            "Follow the scene's start and end frames for preview and export. "
            "Unlock to edit the controller range separately. Emission timing stays independent"
        ),
        options=set(),
        update=_init_manual_range,
    )
    start_time: bpy.props.FloatProperty(
        name="Start Frame",
        update=_start_frame_changed,
        step=100,
        description=(
            "Start of the controller's playback cycle in frames. "
            "Separate from Emit From Frame, which starts new births"
        ),
    )
    stop_time: bpy.props.FloatProperty(
        name="Stop Frame",
        update=_stop_frame_changed,
        step=100,
        description=(
            "Frame where the controller loops, reverses or stops. "
            "Use Until Frame to stop emission earlier"
        ),
    )
    speed: bpy.props.FloatProperty(
        name="Speed",
        update=_simulation_edit,
        description="Base launch speed in scene units per second, not per frame",
    )
    speed_variation: bpy.props.FloatProperty(
        name="Speed Variation",
        update=_simulation_edit,
        description="Random speed spread in scene units per second, up to half this amount above or below Speed",
    )
    declination_angle: bpy.props.FloatProperty(
        name="Declination",
        update=_simulation_edit,
        subtype="ANGLE",
        description="Base launch angle from emitter local +Z. Zero fires along +Z, and 90 degrees fires in the XY plane",
    )
    declination_variation: bpy.props.FloatProperty(
        name="Declination Variation",
        update=_simulation_edit,
        subtype="ANGLE",
        description="Maximum random angle added above or below Tilt. Sets the cone half-angle when Tilt is zero",
    )
    planar_angle: bpy.props.FloatProperty(
        name="Planar Angle",
        update=_simulation_edit,
        subtype="ANGLE",
        description=(
            "Base launch angle around emitter local +Z, from +X toward +Y. "
            "Takes effect whenever Tilt or its variation is nonzero"
        ),
    )
    planar_angle_variation: bpy.props.FloatProperty(
        name="Planar Variation",
        update=_simulation_edit,
        subtype="ANGLE",
        description="Maximum random angle added above or below Planar around local +Z. Set to 180 degrees for a full circle",
    )
    initial_normal: bpy.props.FloatVectorProperty(
        name="Initial Normal",
        size=3,
        default=(1.0, 0.0, 0.0),
        description=(
            "Retained NIF birth normal. "
            "Morrowind ignores particle normals when rendering, so this field has no visible effect"
        ),
    )
    initial_color: bpy.props.FloatVectorProperty(
        name="Initial Color",
        update=_simulation_edit,
        size=4,
        subtype="COLOR",
        soft_min=0.0,
        soft_max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description=(
            "RGBA color and alpha assigned at birth. "
            "A connected Color modifier overwrites this color on the first update"
        ),
    )
    initial_size: _sprite_distance(
        "initial_size",
        "Initial Size",
        "Base sprite half-size in scene units. Grow / Fade multiplies this size per particle",
    )
    emit_start_time: bpy.props.FloatProperty(
        name="Emit From Frame",
        update=_simulation_edit,
        step=100,
        description=(
            "Controller frame when emission begins. "
            "Negative values pre-warm the system so particles are already mid-flight at frame 0"
        ),
    )
    emit_stop_time: bpy.props.FloatProperty(
        name="Until Frame",
        update=_simulation_edit,
        step=100,
        description=(
            "Frame when the emitter stops creating particles. "
            "Existing particles can survive a loop if Reset on Rewind is off"
        ),
    )
    reset_particle_system: bpy.props.BoolProperty(
        name="Reset Particle System",
        update=_simulation_edit,
        description=(
            "Clear active particles and restart emission when the controller loops or rewinds, "
            "instead of keeping particles alive across the wrap"
        ),
    )
    birth_rate: bpy.props.FloatProperty(
        name="Birth Rate",
        min=0.0,
        update=_finite_edit("birth_rate"),
        description=(
            "Particles emitted per second. Zero closes the emission window on export. "
            "The first update can still emit one particle"
        ),
    )

    def _preview_birth_rate(self):
        from ..particles import simulation

        if not self.enabled or not self.controller_present or self.id_data.type != "MESH":
            return 0.0
        try:
            return simulation.birth_rate(self, len(self.id_data.data.vertices))
        except ValueError:
            return -1.0  # Show the interval error in place of the numeric field.

    preview_birth_rate: bpy.props.FloatProperty(
        name="Automatic Birth Rate",
        description="Particles per second calculated from pool capacity and lifespan or emission duration",
        get=_preview_birth_rate,
        options=set(),
    )

    lifespan: bpy.props.FloatProperty(
        name="Lifespan (frames)",
        min=1e-6,
        default=1.0,
        precision=6,
        update=_lifetime_changed,
        step=100,
        description="Base particle lifetime in frames, converted to seconds at the scene frame rate",
    )
    lifespan_variation: bpy.props.FloatProperty(
        name="Variation (frames)",
        update=_lifetime_changed,
        step=100,
        description=(
            "Random lifespan spread in frames, up to half this amount above or below Lifespan. "
            "The spread is limited to keep every lifetime positive"
        ),
    )
    use_birth_rate: bpy.props.BoolProperty(
        name="Use Birth Rate",
        update=_simulation_edit,
        default=True,
        description=(
            "Emit at the explicit Birth Rate per second. "
            "When off, derives a rate from pool capacity divided by Lifespan or the emission window"
        ),
    )
    spawn_on_death: bpy.props.BoolProperty(
        name="Spawn On Death",
        update=_simulation_edit,
        description=(
            "Spawn child particles when particles die. "
            "Children appear at the death position and inherit color and size up to Generations"
        ),
    )
    emitter_width: bpy.props.FloatProperty(
        name="Emitter Width",
        update=_simulation_edit,
        subtype="DISTANCE",
        description="Spawn box size along emitter local X, centered on the emitter",
    )
    emitter_height: bpy.props.FloatProperty(
        name="Emitter Height",
        update=_simulation_edit,
        subtype="DISTANCE",
        description="Spawn box size along emitter local Y, centered on the emitter",
    )
    emitter_depth: bpy.props.FloatProperty(
        name="Emitter Depth",
        update=_simulation_edit,
        subtype="DISTANCE",
        description="Spawn box size along emitter local Z, centered on the emitter",
    )
    spawn_generations: bpy.props.IntProperty(
        name="Spawn Generations",
        update=_simulation_edit,
        min=0,
        description=(
            "Maximum child generations spawned on death, where 0 allows none. "
            "Grow / Fade fades only particles at this generation"
        ),
    )
    spawn_percentage: bpy.props.FloatProperty(
        name="Spawn Percentage",
        update=_simulation_edit,
        default=1.0,
        description="Chance that a dying particle spawns children, from 0 for never to 1 for always",
    )
    spawn_multiplier: bpy.props.IntProperty(
        name="Spawn Multiplier",
        update=_simulation_edit,
        min=0,
        default=1,
        description="Child particles spawned per dying particle that passes Chance, limited by free pool slots",
    )
    spawned_speed_chaos: bpy.props.FloatProperty(
        name="Spawned Speed Chaos",
        update=_simulation_edit,
        description=(
            "Random speed boost for spawned children. "
            "Positive values scale parent speed between 1 and 1 plus this amount"
        ),
    )
    spawned_direction_chaos: bpy.props.FloatProperty(
        name="Spawned Direction Chaos",
        update=_simulation_edit,
        description=(
            "Random direction spread around parent velocity as a fraction of 180 degrees. "
            "Zero matches the parent, and 0.5 fills a hemisphere"
        ),
    )
    static_bound: bpy.props.BoolProperty(
        name="Static Bound",
        description=(
            "Estimate visibility bounds on load. In vanilla Morrowind this can advance the particles "
            "before the emitter is in place. Follow Parent off skips the estimate. Blender skips it too"
        ),
    )
    emitter: bpy.props.PointerProperty(
        name="Emitter",
        type=bpy.types.Object,
        update=_clear_emitter_problem,
        description=(
            "Object that places and orients newborn particles. "
            "Emission stops when no emitter is set or the emitter has App Culled set"
        ),
    )
    emitter_bone: bpy.props.StringProperty(
        name="Emitter Bone",
        update=_simulation_edit,
        description="Armature bone that places and orients newborn particles when Emitter is an armature",
    )

    def controller_range(self, scene):
        """Resolve the cycle in frames for the current scene or the export snapshot."""
        from ..particles import graph

        timing = graph.timing(self, scene)
        return timing.start_time, timing.stop_time

    def birth_duration(self, scene):
        """The divisor for automatic emission, in frames."""
        start, stop = self.controller_range(scene)
        if stop - start >= self.lifespan:
            return self.lifespan
        return self.emit_stop_time - self.emit_start_time

    @property
    def effects(self):
        """The settings of each chain's connected, unmuted effect nodes, in execution order."""
        # The graph module imports the enum lists from this one.
        from ..particles import graph

        return graph.active_effects(self.id_data)
