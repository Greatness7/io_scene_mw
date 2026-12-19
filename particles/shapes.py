"""Widget geometry in emitter or particle model space. No Blender data or scene access."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, isfinite, pi, remainder, sin, sqrt, tau
from typing import Literal

import numpy as np
from mathutils import Matrix, Vector


Symmetry = Literal["SPHERICAL", "CYLINDRICAL", "PLANAR"]
ColliderKind = Literal["NiPlanarCollider", "NiSphericalCollider"]

AXES = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))


@dataclass(frozen=True)
class Emitter:
    center: Vector
    size: Vector | None
    speed: float
    tilt: float
    planar: float
    tilt_variation: float
    planar_variation: float

    def ray(self, tilt_offset=0.0, planar_offset=0.0) -> Vector:
        # Match the Rust emitter, which reverses the launch direction for negative speed.
        tilt, planar = self.tilt + tilt_offset, self.planar + planar_offset
        axis = Vector((cos(planar) * sin(tilt), sin(planar) * sin(tilt), cos(tilt)))
        return -axis if self.speed < 0 else axis

    @property
    def direction(self) -> Vector:
        return self.ray()

    def aimed(self, direction: Vector) -> Emitter:
        axis = -direction if self.speed < 0 else direction
        tilt = atan2(axis.xy.length, axis.z)
        if axis.xy.length < 1e-6:
            return replace(self, tilt=self.tilt + remainder(tilt - self.tilt, tau))

        # Crossing a pole can be expressed as a small change in tilt instead
        # of a half-turn in planar angle. Keep the nearest equivalent angles.
        planar = atan2(axis.y, axis.x)
        if abs(remainder(planar - self.planar, tau)) > pi / 2:
            tilt, planar = -tilt, planar + pi
        return replace(
            self,
            tilt=self.tilt + remainder(tilt - self.tilt, tau),
            planar=self.planar + remainder(planar - self.planar, tau),
        )

    def rotated(self, rotation: Matrix) -> Emitter:
        # About local Z, the spread turns even if the central ray points straight up.
        if rotation.col[2].xy.length < 1e-6 and rotation[2][2] > 0:
            return replace(self, planar=self.planar + atan2(rotation[1][0], rotation[0][0]))
        return self.aimed(rotation @ self.direction)

    def moved(self, delta: Vector) -> Emitter:
        return replace(self, center=self.center + delta)

    def scaled(self, factor: float, axis: int | None) -> Emitter:
        if self.size is None:
            raise ValueError("Array emission uses vertices or segments")
        size = self.size.copy()
        for i in range(3):
            if axis is None or axis == i:
                size[i] *= factor
        return replace(self, size=size)

    def write(self, prop) -> None:
        if self.center.length:
            raise ValueError("Emitter translation must be applied to the emitter object")
        if self.size is not None:
            prop.emitter_width, prop.emitter_height, prop.emitter_depth = self.size
        prop.declination_angle, prop.planar_angle = self.tilt, self.planar


def emitter_of(prop) -> Emitter:
    size = None
    if prop.controller_type != "NiBSPArrayController":
        size = Vector((prop.emitter_width, prop.emitter_height, prop.emitter_depth))
    values = (
        prop.speed,
        prop.declination_angle,
        prop.planar_angle,
        prop.declination_variation,
        prop.planar_angle_variation,
    )
    if not all(isfinite(c) for c in values) or (size is not None and not all(isfinite(c) for c in size)):
        raise ValueError("Invalid emitter geometry")
    return Emitter(Vector(), size, *values)


@dataclass(frozen=True)
class Force:
    center: Vector
    direction: Vector | None
    symmetry: Symmetry
    strength: float
    bomb: bool
    cutoff: float | None

    @property
    def reversed(self) -> bool:
        # Positive spherical gravity attracts. Positive bombs push outward.
        if not self.bomb and self.symmetry == "SPHERICAL":
            return self.strength > 0
        return self.strength < 0

    def moved(self, delta: Vector) -> Force:
        return replace(self, center=self.center + delta)

    def rotated(self, rotation: Matrix) -> Force:
        if self.direction is None:
            raise ValueError("A spherical force has no axis")

        # Direction magnitude affects the force. Keep it even on non-unit imports.
        return replace(self, direction=rotation @ self.direction)

    def write(self, modifier) -> None:
        modifier.position = self.center
        if self.direction is not None:
            modifier.direction = self.direction
        if self.cutoff is not None:
            modifier.bomb_decay = self.cutoff


def force_of(modifier) -> Force:
    """Read only the parameters that describe the current force mode."""
    bomb = modifier.modifier_type == "NiParticleBomb"
    if bomb:
        symmetry = modifier.symmetry_type
        strength = modifier.delta_v

        # Even a cylindrical or planar bomb tests full radial distance first.
        cutoff = modifier.bomb_decay if modifier.decay_type != "NONE" else None
    elif modifier.modifier_type == "NiGravity":
        symmetry = "SPHERICAL" if modifier.force_type == "FORCE_SPHERICAL" else "PLANAR"
        strength = modifier.strength
        cutoff = None
    else:
        raise ValueError("Expected a gravity or bomb modifier")

    center = Vector(modifier.position)
    direction = None if symmetry == "SPHERICAL" else Vector(modifier.direction)
    if not all(isfinite(c) for c in (*center, strength)) or (cutoff is not None and not isfinite(cutoff)):
        raise ValueError("Invalid force geometry")
    if direction is not None and not all(isfinite(c) for c in direction):
        raise ValueError("Invalid force direction")
    return Force(center, direction, symmetry, strength, bomb=bomb, cutoff=cutoff)


@dataclass(frozen=True)
class Sphere:
    center: Vector
    radius: float

    def moved(self, delta: Vector) -> Sphere:
        return replace(self, center=self.center + delta)

    def write(self, collider) -> None:
        collider.position = self.center
        collider.radius = self.radius


@dataclass(frozen=True)
class Plane:
    position: Vector
    x: Vector
    y: Vector
    normal: Vector
    distance: float
    width: float
    height: float

    def frame(self) -> tuple[Vector, Vector, Vector]:
        """Return the hit area's center and two half edges, even for skewed imports.

        The sweep tests n·p = distance and (axis·(p-position))² |axis|² < extent²/2.
        Position needn't be on that plane. Solve the three projections together
        instead of normalizing the imported axes or assuming a rectangular patch.
        """
        axes = Matrix((self.x, self.y, self.normal))
        inverse = axes.inverted()
        center = inverse @ Vector((self.x.dot(self.position), self.y.dot(self.position), self.distance))
        u = inverse.col[0] * (self.width / (sqrt(2) * self.x.length))
        v = inverse.col[1] * (self.height / (sqrt(2) * self.y.length))
        if not all(isfinite(c) for point in (center, u, v) for c in point) or not u.length or not v.length:
            raise ValueError("Invalid plane dimensions")
        return center, u, v

    def moved(self, delta: Vector) -> Plane:
        return replace(self, position=self.position + delta, distance=self.distance + self.normal.dot(delta))

    def rotated(self, rotation: Matrix) -> Plane:
        center, _, _ = self.frame()
        normal = rotation @ self.normal
        return replace(
            self,
            position=center + rotation @ (self.position - center),
            x=rotation @ self.x,
            y=rotation @ self.y,
            normal=normal,
            distance=normal.dot(center),
        )

    def scaled(self, x: float, y: float) -> Plane:
        return replace(self, width=self.width * x, height=self.height * y)

    def write(self, collider) -> None:
        collider.position = self.position
        collider.x_axis = self.x
        collider.y_axis = self.y
        collider.normal = self.normal
        collider.distance = self.distance
        collider.width = self.width
        collider.height = self.height


def shape_of(collider) -> Plane | Sphere:
    position = Vector(collider.position)
    if collider.collider_type == "NiSphericalCollider":
        if not all(isfinite(c) for c in (*position, collider.radius)) or collider.radius <= 0:
            raise ValueError("Invalid sphere")
        return Sphere(position, collider.radius)

    if collider.collider_type != "NiPlanarCollider":
        raise ValueError(f"Unsupported collider type: {collider.collider_type}")

    geometry = (
        *position,
        *collider.x_axis,
        *collider.y_axis,
        *collider.normal,
        collider.distance,
        collider.width,
        collider.height,
    )
    if not all(map(isfinite, geometry)) or collider.width <= 0 or collider.height <= 0:
        raise ValueError("Invalid plane dimensions")
    return Plane(
        position,
        Vector(collider.x_axis),
        Vector(collider.y_axis),
        Vector(collider.normal),
        collider.distance,
        collider.width,
        collider.height,
    )


def fit_shape(kind: ColliderKind, vertices: np.ndarray, relative: Matrix) -> Plane | Sphere:
    """Fit a snapshot of the target mesh. Its local XY defines the plane orientation."""
    if kind not in ("NiPlanarCollider", "NiSphericalCollider"):
        raise ValueError(f"Unsupported collider type: {kind}")
    if not len(vertices):
        raise ValueError("The target mesh has no vertices")

    transform = np.asarray(relative)
    points = vertices @ transform[:3, :3].T + transform[:3, 3]
    if not np.all(np.isfinite(points)):
        raise ValueError("The target has non-finite coordinates")

    if kind == "NiSphericalCollider":
        midpoint = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
        center = relative @ Vector(midpoint)
        radius = float(np.linalg.norm(points - np.asarray(center), axis=1).max())
        if radius <= 0:
            raise ValueError("The target has no volume or extent")
        return Sphere(center, radius)

    # A sheared target can have skewed X and Y axes. Keep its X direction
    # and construct a perpendicular Y in the same plane.
    axes = relative.to_3x3()
    x = axes.col[0].normalized()
    normal = x.cross(axes.col[1]).normalized()
    if not normal.length:
        raise ValueError("The target has a collapsed X or Y axis")
    y = normal.cross(x)

    basis = Matrix((x, y, normal))
    projected = points @ np.asarray(basis).T
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    center = basis.transposed() @ Vector((lower + upper) * 0.5)

    # Plane.frame converts these NIF dimensions back to the measured hit spans.
    width, height, _ = (upper - lower) / sqrt(2)
    if min(width, height) <= 0:
        raise ValueError("The target needs a width and height in its local XY plane")
    return Plane(center, x, y, normal, normal.dot(center), float(width), float(height))
