from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

from ..utils.children import ChildrenView
from ..utils.math import ID44, allclose, la
from ..utils.typing import *

from .NiAVObject import NiAVObject
from .NiDynamicEffect import NiDynamicEffect
from .NiObject import NiObject


def _sort_children_key(child: NiAVObject | None) -> tuple[str, bool, int]:
    name = getattr(child, "name", "").lower()
    if name.startswith("tri "):
        prefix, suffix = name.rsplit(" ", 1)
        if suffix.isnumeric():
            return prefix, True, int(suffix)
    return name, False, 0


if TYPE_CHECKING:
    from ..utils.math import FloatArray
    from .NiBinaryStream import NiBinaryStream
    from .NiGeometry import NiGeometry


def _distance(a: FloatArray, b: FloatArray) -> float:
    return float(la.norm(a[:3, 3] - b[:3, 3]))  # pyright: ignore[reportUnknownMemberType]


def _bind_pose_rank(mesh: NiGeometry) -> int:
    """Visible meshes decide bind poses first, then shadows, which tend to encompass the entire skeleton."""
    if mesh.is_shadow:
        return 1
    return 0 if mesh.name.lower().startswith("tri quadpatch") else 2


class NiNode(NiAVObject):
    effects: list[NiDynamicEffect | None] = []
    _children: list[NiAVObject | None] = []
    _pending_child_indices: list[int] = []

    _refs = (*NiAVObject._refs, "children", "effects")
    _resolve_exclude = ("children",)

    @property
    def children(self) -> Sequence[NiAVObject | None]:
        return ChildrenView(self)

    @children.setter
    def children(self, value: Iterable[NiAVObject | None]) -> None:
        self.replace_children(value)

    @classmethod
    def attributes(cls) -> set[str]:
        runtime = {"_children", "_pending_child_indices"}
        return (super().attributes() - runtime) | {"children"}

    def asdict(self) -> dict[str, object]:
        fields = super().asdict()
        fields["children"] = list(self.children)
        return fields

    def _check_attachable(self, child: object) -> None:
        if not isinstance(child, NiAVObject):
            raise TypeError(f"child must be a NiAVObject, not {type(child).__name__}")
        node: NiAVObject | None = self
        while node is not None:
            if node is child:
                raise ValueError(f"attaching {child!r} to {self!r} would create a cycle")
            node = node._parent

    def attach_child(self, child: NiAVObject, *, first_available: bool = False) -> int:
        """Attach `child`, preserving its local transform, and return its new slot index."""
        self._check_attachable(child)
        if child._parent is not None:
            child._parent.detach_child(child)

        if first_available:
            index = next((i for i, item in enumerate(self._children) if item is None), len(self._children))
        else:
            index = len(self._children)

        if index == len(self._children):
            self._children.append(child)
        else:
            self._children[index] = child
        child._parent = self
        return index

    def set_child(self, index: int, child: NiAVObject | None) -> NiAVObject | None:
        """Set a slot while maintaining ownership; assigning a null tail retains that slot."""
        if type(index) is not int or index < 0:
            raise TypeError("child index must be a non-negative int")
        if index < len(self._children) and self._children[index] is child:
            return child
        if child is not None:
            self._check_attachable(child)

        if index >= len(self._children):
            self._children.extend([None] * (index + 1 - len(self._children)))
        previous = self._children[index]

        if child is not None and child._parent is not None:
            child._parent.detach_child(child)
        if previous is not None:
            previous._parent = None

        self._children[index] = child
        if child is not None:
            child._parent = self
        return previous

    def detach_child(self, child: NiAVObject) -> int:
        """Detach by identity; an interior slot becomes null and a tail removes exactly one slot."""
        for index, item in enumerate(self._children):
            if item is child:
                child._parent = None
                if index == len(self._children) - 1:
                    self._children.pop()
                else:
                    self._children[index] = None
                return index
        raise ValueError(f"{child!r} is not a child of {self!r}")

    def replace_children(self, children: Iterable[NiAVObject | None]) -> None:
        """Replace all slots in order; duplicate children use last-attachment ownership."""
        new = list(children)
        for child in new:
            if child is not None:
                self._check_attachable(child)

        for child in self._children:
            if child is not None:
                child._parent = None
        self._children.clear()
        for index, child in enumerate(new):
            self.set_child(index, child)

    def reorder_children(self, children: Sequence[NiAVObject | None]) -> None:
        """Reorder existing slots without changing ownership or local transforms."""
        new = list(children)
        if len(new) != len(self._children):
            raise ValueError(f"child slot count differs: expected {len(self._children)}, got {len(new)}")

        old_none_count = sum(child is None for child in self._children)
        new_none_count = sum(child is None for child in new)
        if new_none_count != old_none_count:
            raise ValueError(f"null slot count differs: expected {old_none_count}, got {new_none_count}")

        old_ids = sorted(id(child) for child in self._children if child is not None)
        new_ids = sorted(id(child) for child in new if child is not None)
        if new_ids != old_ids:
            raise ValueError("child identities differ; reorder_children cannot add or remove children")

        self._children[:] = new

    def load(self, stream: NiBinaryStream) -> None:
        super().load(stream)
        self._pending_child_indices = stream.read_links()
        self.effects = stream.read_links()

    def resolve_links(self, objects: dict[int, NiObject]) -> None:
        super().resolve_links(objects)
        pending = self._pending_child_indices
        for index, link in enumerate(pending):
            target = objects.get(link) if link != -1 else None
            if target is not None and not isinstance(target, NiAVObject):
                raise TypeError(f"{self!r}: child link {link} resolved to {target!r}, not a NiAVObject")
            self.set_child(index, target)
        pending.clear()

    def save(self, stream: NiBinaryStream) -> None:
        super().save(stream)
        stream.write_links(self.children)
        stream.write_links(self.effects)

    def sort(self, key: Callable[[Any], Any] = _sort_children_key) -> None:
        """Sort the NiNode's children list.

        If no key is provided children will be sorted by their name, with
        special handling for the "Tri (...) N" naming convention, where N
        is interpreted as an integer rather than a string.
        """
        super().sort()
        self.reorder_children(sorted(self.children, key=key))

    def skinned_meshes(self) -> Iterator[NiGeometry]:
        for mesh in self.descendants():
            if getattr(mesh, "skin", None):
                yield cast("NiGeometry", mesh)

    def apply_skins(self, keep_skins: bool = False) -> None:
        for mesh in self.skinned_meshes():
            mesh.apply_skin(keep_skins)

    def calc_bone_bind_poses(self) -> dict[NiAVObject, FloatArray]:
        """Pick one bind pose per bone, relative to this node.

        Every skinned mesh carries its own bind pose for the bones it uses, and they can disagree. Usually the
        whole skeleton just stood elsewhere when the mesh was skinned (e.g. the shadow and quad patch meshes of
        base_anim.nif face opposite ways), so bones picked from different meshes don't fit together as they are.

        Meshes are therefore placed one at a time. Each is moved as a whole to fit the bones it shares with the
        meshes before it, and then only provides the bones that are still missing.

        TODO
        handle bones without defined bind poses
        e.g. any Bip01 stuffs unused in rigging
        """
        pending: dict[NiGeometry, dict[NiAVObject, FloatArray]] = {}
        binds: dict[NiAVObject, FloatArray] = {}

        # collect bind positions
        for mesh in self.skinned_meshes():
            # use the skin's own frame, the one apply_skin and the engine use, not the mesh node's transform
            assert mesh.skin is not None and mesh.skin.root is not None and mesh.skin.data is not None
            skin_to_root = mesh.skin.root.matrix_relative_to(self) @ la.inv(mesh.skin.data.matrix)
            pending[mesh] = {bone: skin_to_root @ la.inv(data.matrix) for bone, data in mesh.bone_influences if bone}

        # bind position priority
        def priority(mesh: NiGeometry) -> tuple[bool, int, int]:
            data = pending[mesh]
            # a mesh sharing no bones can't be fitted yet, another one may still connect it
            return not binds.keys().isdisjoint(data), _bind_pose_rank(mesh), len(data)

        # process bind positions
        while pending:
            mesh = max(pending, key=priority)  # ties go to the first
            data = pending.pop(mesh)

            # fit the mesh on whichever shared bone brings the others closest
            shared = [bone for bone in data if bone in binds]
            if shared:
                fits: list[FloatArray] = [binds[bone] @ la.inv(data[bone]) for bone in shared]
                errors = [max(_distance(fit @ data[bone], binds[bone]) for bone in shared) for fit in fits]
                fit = fits[errors.index(min(errors))]
                for bone, bind in data.items():
                    data[bone] = fit @ bind

            for bone in shared:
                # do the bind positions coincide
                if not allclose(la.solve(data[bone], binds[bone]), ID44, rtol=0, atol=0.001):
                    print(f"MISMATCHED BINDPOSES: {bone} vs {mesh}")

            binds = {**data, **binds}

        # use hierarchical order
        return {bone: binds[bone] for bone in self.descendants() if bone in binds}

    def apply_bone_bind_poses(self, lock_children: bool = False) -> None:
        bind_poses = self.calc_bone_bind_poses()

        for bone, bind in bind_poses.items():
            pose = bone.matrix_relative_to(self)

            # calculate difference
            diff = la.solve(pose, bind)

            if not allclose(diff, ID44, rtol=0, atol=1e-6):
                # update bind pose
                bone.matrix = bone.matrix @ diff

                # correct children
                if lock_children:
                    diff_inv = la.inv(diff)
                    for child in bone.children:
                        if child is not None:
                            child.matrix = child.matrix @ diff_inv
