"""Shift+A particle effects, in menu order. Each named effect owns one or more editable layers."""

from typing import NamedTuple

from . import atmosphere, fire, magic
from .layer import Layer


class Preset(NamedTuple):
    identifier: str
    label: str
    description: str
    layers: tuple[Layer, ...] = ()


# Blender renders None entries as separators in operator_menu_enum.
MENU = (
    Preset("DEFAULT", "Default", "A single upward cone of particles with an optional material"),
    None,
    Preset("TORCH", "Torch", "A narrow flame with a bright core and rising cinders", fire.TORCH),
    Preset("CAMPFIRE", "Campfire", "A broad fire with glowing coals, drifting smoke and embers", fire.CAMPFIRE),
    Preset("FORGE_SPARKS", "Forge Sparks", "A shower of sparks that arc back down under gravity", fire.FORGE_SPARKS),
    None,
    Preset("CHIMNEY_SMOKE", "Chimney Smoke", "A column of smoke that spreads as it rises", atmosphere.CHIMNEY_SMOKE),
    Preset("STEAM_VENT", "Steam Vent", "An angled jet of steam that disperses into vapour", atmosphere.STEAM_VENT),
    Preset("GROUND_MIST", "Ground Mist", "A low fog bank with drifting wisps", atmosphere.GROUND_MIST),
    None,
    Preset("BLIGHT", "Blight", "A red cloud of ash, flakes and glowing motes", magic.BLIGHT),
    Preset("FROST", "Frost", "An icy haze with glinting crystals", magic.FROST),
    Preset("SOUL_TRAP", "Soul Trap", "A violet glow with sparks drawn toward its centre", magic.SOUL_TRAP),
)
ITEMS = [(p.identifier, p.label, p.description) if p else None for p in MENU]
PRESETS = {p.identifier: p for p in MENU if p}
