# Not register_submodule_factory: in Blender 3.6 its unregister can't detach a nested package's modules.
# The imports stay inside the functions so that importing a shared module here doesn't load the editor.


def register():
    from . import editor, initial, preview, runtime, timeline, widgets

    # Restore saved-particle watches before starting any solver.
    initial.register()
    if preview.SUPPORTED:
        runtime.register()

        # Blender draws the first 2D gizmo group last and hit-tests it first.
        # Put the timeline above the emitter and effect widgets.
        timeline.register()

    widgets.register()
    editor.register()


def unregister():
    from . import editor, initial, preview, runtime, timeline, widgets

    editor.unregister()
    widgets.unregister()
    if preview.SUPPORTED:
        timeline.unregister()
        runtime.unregister()
    initial.unregister()
