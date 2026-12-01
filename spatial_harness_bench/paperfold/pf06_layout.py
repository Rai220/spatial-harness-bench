"""Discrete crane poses with persistent material IDs from the PF06 atlas."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cache
from importlib.resources import files

from .rigid import Rigid, rotation_about
from .template import Affine, Bounds, Panel
from .views import DepthSurface, OrthographicView

_FRONT = OrthographicView((1, 0, 0), (0, 1, 0), (0, 0, 1))
_REAR = OrthographicView((-1, 0, 0), (0, 1, 0), (0, 0, -1))
_VIEWS = {"petal-back": (5, _FRONT), "closed-base": (8, _FRONT),
          "final-front": (12, _FRONT), "final-rear": (12, _REAR)}


@dataclass(frozen=True)
class _Material:
    panel: Panel
    wing: str | None


@dataclass(frozen=True)
class _Atlas:
    side: int
    materials: tuple[_Material, ...]
    poses: tuple[tuple[tuple[Affine, int], ...], ...]
    lifts: dict[str, Rigid]
    wire: dict


@cache
def _atlas() -> _Atlas:
    wire = json.loads(files(__package__).joinpath("data", "pf06_atlas.json").read_bytes())
    if wire["schema_version"] != 1 or len(wire["atoms"]) != 144:
        raise ValueError("unsupported PF06 material atlas")
    side = wire["sheet_side_mm"]
    materials = tuple(_Material(Panel(atom["id"], tuple((x * side, y * side) for x, y in atom["polygon_U"])),
                                atom["wing"]) for atom in wire["atoms"])
    if tuple(stage["step"] for stage in wire["stages"]) != tuple(range(1, 12)):
        raise ValueError("PF06 atlas must contain the first eleven completed groups in order")
    poses = tuple(tuple((Affine(*entry["affine"]), entry["layer"]) for entry in stage["material"])
                  for stage in wire["stages"])
    if any(len(stage) != len(materials) for stage in poses):
        raise ValueError("PF06 atlas must preserve all material atoms at every stage")
    axis = wire["wing_lift"]["hinge_y_folded"] * side
    lifts = {wing: rotation_about((0, axis, 0), (side, axis, 0), angle)
             for wing, angle in wire["wing_lift"]["angles_degrees"].items()}
    return _Atlas(side, materials, poses, lifts, wire)


def _flat_pose(affine: Affine, side: int) -> Rigid:
    # Original +U-z is the front of the material, even when a planar
    # reflection makes its normal point away from the viewer.
    parity = 1 if affine.a * affine.d - affine.b * affine.c > 0 else -1
    return Rigid((affine.a, affine.c, 0), (affine.b, affine.d, 0), (0, 0, parity),
                 (affine.tx * side, affine.ty * side, 0))


@cache
def _placements(step: int) -> tuple[tuple[Rigid, int, float], ...]:
    if not 1 <= step <= 12:
        raise ValueError("PF06 supports completed atomic groups 1–12")
    atlas = _atlas()
    result = []
    for material, (affine, rank) in zip(atlas.materials, atlas.poses[min(11, step) - 1], strict=True):
        pose = _flat_pose(affine, atlas.side)
        lift = atlas.lifts.get(material.wing) if step == 12 and material.wing is not None else None
        # The orientation of the common folded plane determines stack order;
        # an individual atom's material parity only determines printed facing.
        result.append((lift.compose(pose), rank, lift.z[2]) if lift else (pose, rank, 1.0))
    return tuple(result)


def _view(state_id: str) -> tuple[int, OrthographicView]:
    try:
        return _VIEWS[state_id]
    except KeyError as exc:
        raise ValueError(f"PF06 has no view {state_id!r}") from exc


@cache
def _surfaces(state_id: str) -> tuple[DepthSurface, ...]:
    step, camera = _view(state_id)
    result = []
    for material, (pose, layer, plane_normal_z) in zip(_atlas().materials, _placements(step), strict=True):
        sign = 1 if camera.toward_camera[2] * plane_normal_z > 0 else -1
        result.append(camera.depth_surface(material.panel, pose, sign * layer))
    return tuple(result)


class _Crane:
    @property
    def id(self) -> str:
        return "crane-v1"

    @property
    def print_bounds(self) -> Bounds:
        side = _atlas().side
        return 0, 0, side, side

    @property
    def view_bounds(self) -> Bounds:
        return -210, -30, 210, 220

    @property
    def panels(self) -> tuple[Panel, ...]:
        return tuple(m.panel for m in _atlas().materials)

    def surfaces(self, state_id: str) -> tuple[DepthSurface, ...]:
        return _surfaces(state_id)

    def stage_pose(self, panel_id: str, step: int) -> Rigid:
        for material, (pose, _, _) in zip(_atlas().materials, _placements(step), strict=True):
            if material.panel.id == panel_id:
                return pose
        raise ValueError(f"PF06 has no material atom {panel_id!r}")

    def pose(self, panel_id: str, state_id: str) -> Rigid:
        step, _ = _view(state_id)
        return self.stage_pose(panel_id, step)

    def public_fold_spec(self) -> dict:
        """Publish normalized charts, without final poses or answer mappings."""
        wire = _atlas().wire
        observed = {5, 8, 11}
        # Do not hand mutable references into the trusted, cached atlas to callers.
        spec = {
            "sheet_side_mm": wire["sheet_side_mm"],
            "coordinates": wire["coordinates"],
            "source": wire["source"],
            "atoms": wire["atoms"],
            "sequence": [{k: group[k] for k in ("step", "label", "parts")}
                         for group in (*wire["stages"], wire["wing_lift"])],
            "stages": [stage for stage in wire["stages"] if stage["step"] in observed],
            "wing_lift": wire["wing_lift"],
            "views": {state: {"step": step, "camera": asdict(camera)} for state, (step, camera) in _VIEWS.items()},
        }
        return json.loads(json.dumps(spec))


CRANE = _Crane()
