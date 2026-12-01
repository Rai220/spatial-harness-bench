"""Independent checks on PF05 material topology, hinges and view witnesses."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import dist, sqrt
from unittest import TestCase

from spatial_harness_bench.paperfold.geometry import area, intersection
from spatial_harness_bench.paperfold.pf05_layout import GADGET
from spatial_harness_bench.paperfold.template import Point, PrintTemplate

_APERTURES = ("aperture-a", "aperture-b")
_POINTS = ((156, 380), (190, 384))
_CARRIER = "ne-north-corner-over"


def _front_at(y: float, z: float, state: str) -> tuple[str, float]:
    """Independent side ray: barycentric containment and increasing camera X."""
    spec = GADGET.public_fold_spec()
    positions = spec["states"][state]["vertices_W"]
    folded = spec["q_vertices"]
    hits: list[tuple[float, int, str]] = []
    for facet in spec["facets"]:
        o, p, q = (positions[key] for key in facet["vertices_Q"])
        py, pz = p[1] - o[1], p[2] - o[2]
        qy, qz = q[1] - o[1], q[2] - o[2]
        det = py * qz - pz * qy
        if abs(det) <= 1e-8:
            continue
        a = ((y - o[1]) * qz - (z - o[2]) * qy) / det
        b = (py * (z - o[2]) - pz * (y - o[1])) / det
        if min(a, b, 1 - a - b) < -1e-12:
            continue
        fo, fp, fq = (folded[key] for key in facet["vertices_Q"])
        winding = ((fp[0] - fo[0]) * (fq[1] - fo[1]) - (fp[1] - fo[1]) * (fq[0] - fo[0]))
        rank = facet["layer_bottom_to_top"]
        rank = rank if det * winding > 0 else 3 - rank
        depth = o[0] + a * (p[0] - o[0]) + b * (q[0] - o[0])
        hits.append((round(depth, 8), rank, facet["panel"]))
    depth, _, panel = max(hits)
    return panel, depth


class PF05MaterialLayoutTests(TestCase):
    def test_material_chart_tiles_exactly_one_uncut_sheet(self):
        layout: PrintTemplate = GADGET
        self.assertEqual(layout.print_bounds, (-400, -400, 400, 400))
        panels = layout.panels
        self.assertEqual(len({p.id for p in panels}), 32)
        counts: Counter[tuple[Point, ...]] = Counter()
        for panel in panels:
            self.assertEqual(len(panel.polygon), 3)
            self.assertEqual(area(panel.polygon), 20000)
            for x, y in panel.polygon:
                self.assertLessEqual(max(abs(x), abs(y)), 400)
            pairs = zip(panel.polygon, (*panel.polygon[1:], panel.polygon[0]), strict=True)
            for a, b in pairs:
                counts[tuple(sorted((a, b)))] += 1
        for left, right in combinations(panels, 2):
            self.assertFalse(intersection(left.polygon, right.polygon))
        self.assertEqual(sum(area(p.polygon) for p in panels), 800**2)
        self.assertEqual(sum(dist(a, b) for (a, b), n in counts.items() if n == 1), 4 * 800)
        for edge, count in counts.items():
            boundary = any(len({p[i] for p in edge}) == 1 and abs(edge[0][i]) == 400 for i in range(2))
            self.assertEqual(count, 1 if boundary else 2)

    def test_apertures_are_coupled_isometries_with_disjoint_xy_sectors(self):
        spec = GADGET.public_fold_spec()
        sectors = {tuple(f["vertices_Q"]) for f in spec["facets"]}
        self.assertEqual(len(sectors), 8)
        for state in _APERTURES:
            world = spec["states"][state]["vertices_W"]
            xy = [tuple(world[v][:2] for v in triangle) for triangle in sectors]
            for triangle in sectors:
                a, b, c = (world[v] for v in triangle)
                self.assertAlmostEqual(dist(a, b), 200)
                self.assertAlmostEqual(dist(a, c), 200 * sqrt(2))
                self.assertAlmostEqual(dist(b, c), 200)
            for a, b in combinations(xy, 2):
                self.assertAlmostEqual(area(intersection(a, b)), 0)
        a = spec["states"]["aperture-a"]["vertices_W"]
        b = spec["states"]["aperture-b"]["vertices_W"]
        self.assertEqual(a["east"], (160, 0, 120))
        self.assertEqual(a["north"], (0, 120, 160))
        self.assertEqual(b["east"], (120, 0, 160))
        self.assertEqual(b["north"], (0, 160, 120))

    def test_each_material_vertex_moves_consistently_across_incident_facets(self):
        spec = GADGET.public_fold_spec()
        lift = spec["states"]["reveal"]["lift"]
        self.assertEqual(set(lift["raised_panels"]),
                         {"ne-north-tip", "ne-north-corner-over", "nw-north-tip", "nw-north-corner-over"})
        for state in (*_APERTURES, "reveal"):
            worlds = {}
            for panel in GADGET.panels:
                pose = GADGET.pose(panel.id, state)
                for u in panel.polygon:
                    w = pose.point((*u, 0))
                    reference = worlds.setdefault(u, w)
                    self.assertAlmostEqual(dist(w, reference), 0, places=8)
            for surface in GADGET.surfaces(state):
                self.assertEqual(len(surface.polygon), 3)
                for x, y in surface.polygon:
                    self.assertLessEqual(max(abs(x), abs(y)), 240)
        self.assertEqual(len(GADGET.surfaces("reveal")), 32)

    def test_front_material_switches_within_the_same_camera(self):
        # Both this ray and all projected sectors lie in the viewport; a
        # fixed painter order or disappearance outside the frame is not a witness.
        for state, expected, depth in (
            ("aperture-a", _CARRIER, 16.31410043),
            ("aperture-b", "ne-east-corner-under", 158.99116836),
        ):
            with self.subTest(state=state):
                owner, hit = _front_at(100, 118, state)
                self.assertEqual(owner, expected)
                self.assertAlmostEqual(hit, depth, places=7)
                surface = next(s for s in GADGET.surfaces(state) if s.panel == owner)
                self.assertIsNotNone(surface.depth)
                if surface.depth is not None:
                    self.assertAlmostEqual(surface.depth.at((100, 118)), depth, places=7)

    def test_literal_print_witnesses_and_their_raised_packet(self):
        expected: dict[str, tuple[Point, Point]] = {
            "aperture-a": ((101.4593075976, 118.9055193018), (120.2874460781, 147.2844154414)),
            "aperture-b": ((126.2208605237, 91.7055193018), (153.1366884189, 112.4844154414)),
            "reveal": ((20, 178), (16, 195)),
        }
        for state, points in expected.items():
            surface = next(s for s in GADGET.surfaces(state) if s.panel == _CARRIER)
            self.assertTrue(surface.print_visible)
            for source, dest in zip(_POINTS, points, strict=True):
                self.assertAlmostEqual(dist(surface.projection.point(source), dest), 0, places=8)
        self.assertEqual(_front_at(*expected["aperture-a"][0], "aperture-a")[0], _CARRIER)
        self.assertEqual(_front_at(*expected["aperture-a"][1], "aperture-a")[0], _CARRIER)
        self.assertEqual(_front_at(*expected["aperture-b"][0], "aperture-b")[0], "ne-east-corner-under")
        self.assertEqual(_front_at(*expected["aperture-b"][1], "aperture-b")[0], _CARRIER)
