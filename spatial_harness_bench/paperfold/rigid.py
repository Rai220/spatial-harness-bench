"""Rigid transforms for the spatial PaperFold tasks, separate from the envelope."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

type Point3 = tuple[float, float, float]

_X: Point3 = (1, 0, 0)
_Y: Point3 = (0, 1, 0)
_Z: Point3 = (0, 0, 1)


def _add(a: Point3, b: Point3) -> Point3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _sub(a: Point3, b: Point3) -> Point3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _scaled(factor: float, v: Point3) -> Point3:
    return factor * v[0], factor * v[1], factor * v[2]


def _dot(a: Point3, b: Point3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Point3, b: Point3) -> Point3:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


@dataclass(frozen=True)
class Rigid:
    """A proper rotation (stored by columns) followed by translation."""

    x: Point3 = _X
    y: Point3 = _Y
    z: Point3 = _Z
    translation: Point3 = (0, 0, 0)

    def vector(self, v: Point3) -> Point3:
        """Transform a displacement or normal, without translating it."""
        return _add(_add(_scaled(v[0], self.x), _scaled(v[1], self.y)), _scaled(v[2], self.z))

    def point(self, p: Point3) -> Point3:
        return _add(self.vector(p), self.translation)

    def compose(self, inner: Rigid) -> Rigid:
        """Return self∘inner: first change the local frame, then embed it."""
        return Rigid(self.vector(inner.x), self.vector(inner.y), self.vector(inner.z), self.point(inner.translation))


def unit_axis(start: Point3, end: Point3) -> Point3:
    if not all(map(isfinite, (*start, *end))):
        raise ValueError("hinge endpoints must be finite")
    dx, dy, dz = _sub(end, start)
    length = hypot(dx, dy, dz)
    if not isfinite(length) or length == 0:
        raise ValueError("hinge axis needs two distinct, finite endpoints")
    return dx / length, dy / length, dz / length


def rotation_about(start: Point3, end: Point3, degrees: float) -> Rigid:
    """Right-handed rotation about the oriented line from start to end."""
    axis = unit_axis(start, end)
    if not isfinite(degrees) or abs(degrees) > 360:
        raise ValueError("fold angle must be finite and within ±360 degrees")
    if degrees % 90 == 0:
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(degrees / 90) % 4]
    else:
        angle = radians(degrees)
        c, s = cos(angle), sin(angle)

    def rotate(v: Point3) -> Point3:
        return _add(_add(_scaled(c, v), _scaled(s, _cross(axis, v))), _scaled((1 - c) * _dot(axis, v), axis))

    return Rigid(rotate(_X), rotate(_Y), rotate(_Z), _sub(start, rotate(start)))
