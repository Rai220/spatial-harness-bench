"""Orthographic views of planar material panels in a rigid fold."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose

from .depth import DepthPlane, OpaqueProjection
from .rigid import Point3, Rigid
from .template import Affine, Panel, Surface

_VIEW_EPS = 1e-10


def _dot(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass(frozen=True)
class DepthSurface(Surface):
    """Opaque material and its depth over V, if the face projects to area."""

    depth: DepthPlane | None
    layer: int

    def opaque_projection(self) -> OpaqueProjection | None:
        if self.depth is None:
            return None
        return OpaqueProjection(self.polygon, self.depth, self.layer)


@dataclass(frozen=True)
class OrthographicView:
    """World axes for view x, view y, and depth positive toward the viewer."""

    x_axis: Point3
    y_axis: Point3
    toward_camera: Point3

    def __post_init__(self) -> None:
        axes = (self.x_axis, self.y_axis, self.toward_camera)
        if any(not isclose(_dot(a, b), float(i == j), rel_tol=0, abs_tol=_VIEW_EPS)
               for i, a in enumerate(axes) for j, b in enumerate(axes)):
            raise ValueError("orthographic camera axes must be orthonormal")

    def affine(self, pose: Rigid) -> Affine:
        """Project the panel's original U plane (z=0) through its world pose."""
        return Affine(_dot(self.x_axis, pose.x), _dot(self.x_axis, pose.y),
                      _dot(self.y_axis, pose.x), _dot(self.y_axis, pose.y),
                      _dot(self.x_axis, pose.translation), _dot(self.y_axis, pose.translation))

    def surface(self, panel: Panel, pose: Rigid) -> Surface:
        projection = self.affine(pose)
        # Camera chart parity does not determine whether the print faces the camera.
        front = _dot(self.toward_camera, pose.z) > _VIEW_EPS
        return Surface(panel.id, projection, projection.polygon(panel.polygon), front)

    def depth_surface(self, panel: Panel, pose: Rigid, layer: int) -> DepthSurface:
        projected = self.surface(panel, pose)
        if abs(_dot(self.toward_camera, pose.z)) <= _VIEW_EPS:
            return DepthSurface(panel.id, projected.projection, projected.polygon, False, None, layer)
        u = projected.projection.inverse()
        dzx = _dot(self.toward_camera, pose.x)
        dzy = _dot(self.toward_camera, pose.y)
        origin = _dot(self.toward_camera, pose.translation)
        depth = DepthPlane(dzx * u.a + dzy * u.c, dzx * u.b + dzy * u.d, origin + dzx * u.tx + dzy * u.ty)
        return DepthSurface(panel.id, projected.projection, projected.polygon, projected.print_visible, depth, layer)
