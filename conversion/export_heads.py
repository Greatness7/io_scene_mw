"""Lay out exported character heads the way the engine's lip-sync and blinking expect.

Morrowind animates a head body part only when the part's root is a node whose first extra data is a
`NiTextKeyExtraData` naming "Talk: Start/Stop" or "Blink: Start/Stop" (`ActorAnimationData::setHead`).
It then drives the first `NiGeometry` among the root's direct children with its own morph times, so a
shape nested deeper, or behind another shape, never moves. Vanilla heads are a plain `NiNode` holding
one `NiTriShape` with a clamped `NiGeomMorpherController`.

This module imports nothing from bpy; it works on the finished NIF tree.
"""

from __future__ import annotations

from collections.abc import Callable

from es3 import nif

# The engine finds these with a case-sensitive substring search, so a grouped key still counts.
HEAD_TEXT_KEYS = ("Talk: Start", "Talk: Stop", "Blink: Start", "Blink: Stop")


def find_head_text_keys(root: nif.NiAVObject) -> tuple[nif.NiAVObject, nif.NiTextKeyExtraData] | None:
    """Return the first object, `root` included, whose text keys name a head animation, with those keys."""
    for node in (root, *root.descendants(breadth_first=True)):
        text_data = node.extra_datas.find_type(nif.NiTextKeyExtraData)
        if text_data is not None and is_head_text_data(text_data):
            return node, text_data
    return None


def is_head_text_data(text_data: nif.NiTextKeyExtraData) -> bool:
    return any(key in text for text in text_data.values.tolist() for key in HEAD_TEXT_KEYS)


def prepare_head_root(
    root: nif.NiAVObject,
    owner: nif.NiAVObject,
    text_data: nif.NiTextKeyExtraData,
    root_name: str,
    warn: Callable[[str], None],
) -> nif.NiAVObject:
    """Return the file root for a head whose text keys sit on `owner`, after fixing what is safe to fix.

    Clamps every morph controller, and wraps a lone shape root in a `NiNode` that takes over its text keys.
    Layouts that would need the author's hierarchy changed are reported through `warn` and left as they are.
    """
    clamp_morphs(root)

    if owner is not root:
        warn(
            f"'{owner.name}' has head text keys (Talk/Blink), but the engine reads them only from the root; "
            "move the pose markers to the root object, or the head will not lip-sync or blink"
        )
        return root

    # A lone mesh exports as its own root, but the engine reads the text keys only from a node.
    if not isinstance(root, nif.NiNode):
        root.extra_datas.remove(text_data)
        root = nif.NiNode(name=root_name, children=[root])
        root.extra_datas.appendleft(text_data)

    check_head_shapes(root, warn)
    return root


def clamp_morphs(root: nif.NiAVObject) -> None:
    """Make every morph controller under `root` CLAMP.

    The engine updates a head's morphs twice a frame, with the actor's animation clock and then with the
    lip-sync time. A controller accumulates the time between updates, and CYCLE drops any forward jump of
    more than a second, so its time drifts away from the lip-sync time and the face plays random poses.
    """
    for node in (root, *root.descendants()):
        for controller in node.controllers:
            if isinstance(controller, nif.NiGeomMorpherController):
                controller.cycle_type = "CLAMP"


def check_head_shapes(root: nif.NiAVObject, warn: Callable[[str], None]) -> None:
    """Warn about morphed shapes the engine will not animate, given text keys already on `root`."""
    children = root.children if isinstance(root, nif.NiNode) else ()
    driven = next((child for child in children if isinstance(child, nif.NiGeometry)), None)

    morphed = [
        node
        for node in (root, *root.descendants())
        if isinstance(node, nif.NiGeometry) and node.controllers.find_type(nif.NiGeomMorpherController)
    ]
    if driven not in morphed:
        warn(
            f"Head '{root.name}': the engine animates only the first shape directly under the root, "
            "and there is none with animated shape keys"
        )
        return

    for shape in morphed:
        if shape is not driven:
            warn(
                f"Head '{root.name}': shape keys on '{shape.name}' will not animate; the engine lip-syncs "
                "and blinks only the first shape directly under the root"
            )
