"""Validate collider geometry and read the authored values for the Rust solver."""

from __future__ import annotations

import math
from typing import Any, NamedTuple


Vector = tuple[float, ...]
Axis = tuple[Vector, float]


# native._controller unpacks these tuples positionally into PyController.add_plane
# and add_sphere. Keep field order in sync with mw_particles/src/lib.rs.
class Plane(NamedTuple):
    position: Vector
    bounce: float
    normal: Vector
    distance: float
    axes: tuple[Axis, Axis]


class Sphere(NamedTuple):
    position: Vector
    bounce: float
    radius: float


def _check_finite(number, *values):
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Collider {number} requires finite geometry and bounce")


def validate(effects: Any) -> list[Plane | Sphere]:
    """Return the checked geometry in wire order so each preview uses the same values it validated."""
    colliders: list[Plane | Sphere] = []
    for number, collider in enumerate(effects.colliders, 1):
        kind = collider.collider_type
        position, bounce = collider.position[:], collider.bounce

        if kind == "NiPlanarCollider":
            normal, distance = collider.normal[:], collider.distance
            x_axis, width = collider.x_axis[:], collider.width
            y_axis, height = collider.y_axis[:], collider.height

            _check_finite(number, bounce, *position, *normal, distance, *x_axis, width, *y_axis, height)
            if not any(normal) or not any(x_axis) or not any(y_axis):
                raise ValueError(f"Collider {number} requires nonzero plane normal and axes")
            if width <= 0 or height <= 0:
                raise ValueError(f"Collider {number} requires positive plane width and height")
            surface = Plane(position, bounce, normal, distance, ((x_axis, width), (y_axis, height)))

        elif kind == "NiSphericalCollider":
            radius = collider.radius
            _check_finite(number, bounce, *position, radius)
            if radius <= 0:
                raise ValueError(f"Collider {number} requires a positive sphere radius")
            surface = Sphere(position, bounce, radius)
        else:
            raise ValueError(f"Collider {number} has an unsupported type: {kind}")

        if bounce < 0:
            raise ValueError(f"Collider {number} requires nonnegative bounce")
        colliders.append(surface)
    return colliders
