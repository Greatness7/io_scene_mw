import bpy

from .addon_updater import UpdateApply, UpdateCheck, UpdateLimit, UpdateNotes
from .create_shader import CreateShader
from .export_scene import ExportScene
from .import_scene import ImportScene
from . import particle_preview
from .particle_preview import (
    ParticlePreviewCameraEnter, ParticlePreviewCameraLeave, ParticlePreviewRefresh, ParticlePreviewSwitchLive,
)
from .particle_properties import (
    ParticleClearImportProblem,
    ParticleColliderAdd, ParticleColliderMove, ParticleColliderRemove,
    ParticleColorKeyAdd, ParticleColorKeyRemove, ParticleCreateEmitter, ParticleEnableColors,
    ParticleDiscardActive, ParticleMarkAnimated, ParticleMatchEmissionRange,
    ParticleModifierAdd, ParticleModifierMove, ParticleModifierRemove,
    ParticlePoolResize, ParticleSystemCreate,
)
from .upgrade_materials import UpgradeMaterials

from .developer_extras import CleanMaterials, ShowRadius  # isort:skip

classes = (
    UpdateApply,
    UpdateCheck,
    UpdateLimit,
    UpdateNotes,
    CleanMaterials,
    CreateShader,
    ExportScene,
    ImportScene,
    ParticlePreviewRefresh,
    ParticlePreviewSwitchLive,
    ParticlePreviewCameraEnter,
    ParticlePreviewCameraLeave,
    ParticleSystemCreate,
    ParticlePoolResize,
    ParticleDiscardActive,
    ParticleMatchEmissionRange,
    ParticleClearImportProblem,
    ParticleCreateEmitter,
    ParticleMarkAnimated,
    ParticleModifierAdd,
    ParticleModifierRemove,
    ParticleModifierMove,
    ParticleColorKeyAdd,
    ParticleColorKeyRemove,
    ParticleEnableColors,
    ParticleColliderAdd,
    ParticleColliderRemove,
    ParticleColliderMove,
    ShowRadius,
    UpgradeMaterials,
)

_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)
_handlers = (
    (bpy.app.handlers.load_post, particle_preview.load_post),
    (bpy.app.handlers.undo_post, particle_preview.camera_history_post),
    (bpy.app.handlers.redo_post, particle_preview.camera_history_post),
)


def register():
    _register_classes()
    for handlers, handler in _handlers:
        if handler not in handlers:
            handlers.append(handler)


def unregister():
    particle_preview.clear_sessions()
    for handlers, handler in _handlers:
        if handler in handlers:
            handlers.remove(handler)
    _unregister_classes()
