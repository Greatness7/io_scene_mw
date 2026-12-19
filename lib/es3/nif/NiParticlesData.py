from __future__ import annotations

from ..utils.math import zeros
from ..utils.typing import *

from .NiBinaryStream import NiBinaryStream
from .NiGeometryData import NiGeometryData


class NiParticlesData(NiGeometryData):
    num_particles: uint16 = 0
    particle_radius: float32 = 0.0
    num_active: uint16 = 0
    has_sizes: bool = False
    sizes: ndarray = zeros(0)

    def load(self, stream: NiBinaryStream) -> None:
        super().load(stream)
        self.num_particles = stream.read_ushort()
        self.particle_radius = stream.read_float()
        self.num_active = stream.read_ushort()
        self.has_sizes = stream.read_bool()
        if self.has_sizes:
            self.sizes = stream.read_floats(len(self.vertices))

    def save(self, stream: NiBinaryStream) -> None:
        super().save(stream)
        stream.write_ushort(self.num_particles)
        stream.write_float(self.particle_radius)
        stream.write_ushort(self.num_active)
        num_sizes = len(self.sizes)
        stream.write_bool(num_sizes if len(self.vertices) else self.has_sizes)
        if num_sizes:
            stream.write_floats(self.sizes)

    def apply_scale(self, scale: float) -> None:
        super().apply_scale(scale)
        self.particle_radius *= scale
