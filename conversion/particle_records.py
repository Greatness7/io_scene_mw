"""Keep unused NIF particle records representable when changing units."""

from __future__ import annotations

import numpy as np
from es3 import nif


def clean_inactive_records(controller: nif.NiParticleSystemController, time_scale: float, scale: float) -> None:
    # AddNewParticle overwrites these fields before use (0x70A240 and 0x724230).
    # Some files leave arbitrary bits here. Check before scaling or narrowing to float32.
    unused = controller.particles[controller.num_active_particles :]
    if not unused:
        return
    limit = float(np.finfo(np.float32).max)
    time_limit = limit / max(1.0, abs(time_scale))
    for record in unused:
        if not abs(record.age) <= time_limit:
            record.age = 0.0
        if not abs(record.lifespan) <= time_limit:
            record.lifespan = 0.0
        if not abs(record.last_update) <= time_limit:
            record.last_update = 0.0

    velocities = np.asarray([record.velocity for record in unused])
    valid = np.abs(velocities) <= limit / max(1.0, abs(scale))
    for row in np.flatnonzero(~valid.all(axis=1)):
        unused[row].velocity[~valid[row]] = 0.0
