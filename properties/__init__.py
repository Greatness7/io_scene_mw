import bpy

from .material_properties import MaterialProperties, TextureProperties
from .object_properties import LODRange, ObjectProperties
from .particle_properties import (
    ParticleColliderProperties,
    ParticleColorKeyProperties,
    ParticleModifierProperties,
    ParticleSystemProperties,
)

classes = (
    TextureProperties,
    MaterialProperties,
    ParticleColorKeyProperties,
    ParticleModifierProperties,
    ParticleColliderProperties,
    ParticleSystemProperties,
    LODRange,
    ObjectProperties,
)

register, unregister = bpy.utils.register_classes_factory(classes)
