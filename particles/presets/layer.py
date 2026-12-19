"""One emitter, particle pool and sprite material. Distances are game units, times seconds and angles degrees."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil


Vector3 = tuple[float, float, float]
Color = tuple[float, float, float, float]
ColorKeys = tuple[tuple[float, Color], ...]


def ramp(rgb: Vector3, *points: tuple[float, float]) -> ColorKeys:
    """Vary opacity over normalized particle age, keeping the same tint."""
    return tuple((age, (*rgb, alpha)) for age, alpha in points)


@dataclass(frozen=True, slots=True)
class Layer:
    name: str
    texture: str
    radius: float
    speed: float
    birth_rate: float
    lifespan: float
    speed_variation: float = 0
    lifespan_variation: float = 0
    cone: float = 0
    position: Vector3 = (0, 0, 0)
    box: Vector3 = (0, 0, 0)
    tilt: float = 0
    gravity: Vector3 = (0, 0, 0)
    pull: float = 0
    grow: float = 0
    fade: float = 0
    color: Color = (1, 1, 1, 1)
    keys: ColorKeys = ()
    emission: Vector3 = (0, 0, 0)
    additive: bool = False

    @property
    def max_lifespan(self) -> float:
        # Morrowind samples half the lifespan variation on either side of the base value.
        return self.lifespan + self.lifespan_variation / 2

    @property
    def capacity(self) -> int:
        # Leave room for the extra birth at startup and the frame when births and deaths coincide.
        return ceil(self.birth_rate * self.max_lifespan) + 2
