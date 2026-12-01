"""Literal area and depth controls for the next layered PaperFold tasks."""

from unittest import TestCase

from spatial_harness_bench.paperfold.depth import DepthPlane, OpaqueProjection, projected_visible_fraction
from spatial_harness_bench.paperfold.geometry import GeometryLimit, rectangle


class TestPaperFoldDepth(TestCase):
    def test_depth_order_can_change_within_projected_overlap(self):
        tile = rectangle((-1, -1, 1, 1))
        target = DepthPlane()
        # Each mask projects over the whole tile, but only a different
        # third is actually nearer. The unoccluded strip is 2/3 wide.
        masks = (OpaqueProjection(tile, DepthPlane(x=1, constant=-1/3), 0),
                 OpaqueProjection(tile, DepthPlane(x=-1, constant=-1/3), 0))
        for opaque in (masks, masks[::-1]):
            self.assertAlmostEqual(projected_visible_fraction(tile, target, 0, opaque, (-1, -1, 1, 1)), 1/3)

    def test_depth_cut_through_two_vertices(self):
        viewport = (0, 0, 2, 2)
        tile = rectangle(viewport)
        sloped = OpaqueProjection(tile, DepthPlane(x=1, y=-1), 0)
        self.assertAlmostEqual(projected_visible_fraction(tile, DepthPlane(), 0, (sloped,), viewport), 0.5)

    def test_two_opaque_masks_cover_union_not_sum(self):
        tile = rectangle((0, 0, 4, 4))
        masks = (OpaqueProjection(rectangle((0, 0, 2, 4)), DepthPlane(constant=1), 0),
                 OpaqueProjection(rectangle((1, 0, 3, 4)), DepthPlane(constant=2), 0))
        self.assertAlmostEqual(projected_visible_fraction(tile, DepthPlane(), 0, masks, (0, 0, 4, 4)), 4/16)

    def test_material_order_resolves_only_coplanar_overlap(self):
        viewport = (0, 0, 2, 2)
        tile = rectangle(viewport)
        coplanar = DepthPlane(x=2, y=3, constant=7)
        mask = OpaqueProjection(tile, coplanar, 1)
        self.assertAlmostEqual(projected_visible_fraction(tile, coplanar, 0, (mask,), viewport), 0)
        self.assertAlmostEqual(projected_visible_fraction(tile, coplanar, 2, (mask,), viewport), 1)
        with self.assertRaises(GeometryLimit):
            projected_visible_fraction(tile, coplanar, 1, (mask,), viewport)
        farther = OpaqueProjection(tile, DepthPlane(x=2, y=3, constant=6), 50)
        self.assertAlmostEqual(projected_visible_fraction(tile, coplanar, 0, (farther,), viewport), 1)

    def test_tiny_overlap_near_intersection_is_not_a_coplanar_tie(self):
        viewport = (0, 0, 1, 1)
        tile = rectangle(viewport)
        mask = OpaqueProjection(rectangle((0, 0, 1e-10, 1)), DepthPlane(x=1), 0)
        self.assertAlmostEqual(projected_visible_fraction(tile, DepthPlane(), 0, (mask,), viewport),
                               1 - 1e-10, places=13)

    def test_clipping_uses_full_projected_tile_as_denominator(self):
        tile = rectangle((-1, 0, 3, 2))
        viewport = (0, 0, 2, 2)
        blank = OpaqueProjection(rectangle(viewport), DepthPlane(x=1, constant=-1), 0)
        # Viewport retains half of the projected tile; the opaque blank plane
        # covers half of that area (the part with nearer depth x−1>0).
        self.assertAlmostEqual(projected_visible_fraction(tile, DepthPlane(), 0, (blank,), viewport), 0.25)
