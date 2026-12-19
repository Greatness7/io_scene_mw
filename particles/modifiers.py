"""Read particle color keys and validate modifiers for export."""

from __future__ import annotations

import math
from typing import Any


def color_keys(modifier: Any, number: int) -> list[tuple[float, tuple[float, ...]]]:
    """Read and validate a linear colour ramp in its authored order."""
    keys = []
    previous = -math.inf
    for key in modifier.color_keys:
        time = key.time
        if not math.isfinite(time) or time <= previous:
            raise ValueError(f"Colour modifier {number} requires finite, increasing key times")
        color = key.color[:]
        if not all(0.0 <= channel <= 1.0 for channel in color):
            raise ValueError(f"Colour modifier {number} requires finite RGBA values between zero and one")
        keys.append((time, color))
        previous = time
    return keys


def validate(effects: Any) -> None:
    """Check active modifiers before export."""
    for number, modifier in enumerate(effects.modifiers, 1):
        if modifier.modifier_type == "NiParticleColorModifier":
            color_keys(modifier, number)
        elif modifier.modifier_type == "NiParticleBomb" and modifier.decay_type != "NONE":
            if not math.isfinite(modifier.bomb_decay):
                raise ValueError(f"Bomb modifier {number} requires a finite Cutoff when decay is enabled")
