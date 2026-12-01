"""Independent controls for the persistent PF06 material chart and cameras."""

from itertools import combinations
import json
from math import dist, sqrt
from unittest import TestCase

from spatial_harness_bench.paperfold.depth import projected_visible_fraction
from spatial_harness_bench.paperfold.geometry import area, contains, intersection, rectangle
from spatial_harness_bench.paperfold.pf06_ink import Paint, projected_paint
from spatial_harness_bench.paperfold.pf06_layout import CRANE
from spatial_harness_bench.paperfold.template import Polygon


class TestPF06Layout(TestCase):
    def assert_points_close(self, a, b, tolerance=1e-6):
        self.assertLessEqual(dist(a, b), tolerance)

    def test_original_material_atom_ids_and_uncut_square(self):
        panels = CRANE.panels
        self.assertEqual(len({p.id for p in panels}), 144)
        sheet = rectangle((0, 0, 200, 200))
        self.assertAlmostEqual(sum(area(p.polygon) for p in panels), 40_000, places=6)
        for panel in panels:
            self.assertTrue(contains(sheet, panel.polygon, 1e-8), panel.id)
        for a, b in combinations(panels, 2):
            self.assertLess(area(intersection(a.polygon, b.polygon)), 1e-6, (a.id, b.id))
        for step in range(1, 13):
            for panel in panels:
                pose = CRANE.stage_pose(panel.id, step)
                for (x, y), (u, v) in combinations(panel.polygon, 2):
                    self.assertAlmostEqual(dist(pose.point((x, y, 0)), pose.point((u, v, 0))),
                                           dist((x, y), (u, v)), places=7)

    def test_shared_material_vertices_agree_in_all_completed_groups(self):
        panels = CRANE.panels
        # The rounded authored polygons preserve most shared endpoints exactly.
        # For a coincident pair of U vertices the two independently carried
        # material charts must agree after *every* atomic group.
        contacts = {}
        for panel in panels:
            for x, y in panel.polygon:
                key = round(x, 6), round(y, 6)
                contacts.setdefault(key, []).append((panel.id, (x, y, 0)))
        tested = 0
        for coincident in contacts.values():
            for (left_id, a), (right_id, b) in combinations(coincident, 2):
                for step in range(1, 13):
                    self.assert_points_close(CRANE.stage_pose(left_id, step).point(a),
                                             CRANE.stage_pose(right_id, step).point(b))
                tested += 1
        self.assertGreater(tested, 250)

    def test_opposite_wing_lifts_and_intermediate_material_witness(self):
        # These are literal reference controls from the material-trace audit,
        # separate from the runtime atlas reader and orthographic projection.
        references = (
            ("m120", (66.2212, 11.6918, 0), (55.092811, 76.293913, 31.664100)),
            ("m007", (188.3082, 133.7788, 0), (55.092811, 76.293913, -31.664100)),
            ("m051", (1.8208, 183.5124, 0), (58.363841, 131.196129, 0)),
            ("m071", (140.9034, 16.2762, 0), (70.727007, 87.225686, 0)),
        )
        for panel, point, expected in references:
            self.assert_points_close(CRANE.pose(panel, "final-front").point(point), expected, 3e-6)
        inter = (52.5048, 170.963, 0)
        self.assert_points_close(CRANE.pose("m053", "petal-back").point(inter), (112.3843562, 88.9165562, 0))
        self.assert_points_close(CRANE.pose("m053", "closed-base").point(inter), (104.025225, 94.501949, 0))
        self.assert_points_close(CRANE.pose("m053", "final-front").point(inter), (71.993914, 95.900466, 0))
        self.assertGreater(CRANE.pose("m120", "final-front").z[2], 0)
        self.assertLess(CRANE.pose("m007", "final-front").z[2], 0)
        self.assertEqual(CRANE.pose("m051", "final-front").z, (0, 0, 1))
        self.assertEqual(CRANE.pose("m071", "final-front").z, (0, 0, -1))

    def test_complete_proof_patches_change_visibility_not_just_centers(self):
        # 0.4 mm squares verified over their full polygons, not raster samples.
        patches = (("m120", (66.2212, 11.6918), "final-front"),
                   ("m007", (188.3082, 133.7788), "final-rear"),
                   ("m051", (1.8208, 183.5124), "final-front"),
                   ("m071", (140.9034, 16.2762), "final-rear"),
                   ("m053", (52.5048, 170.963), "petal-back"),
                   ("m068", (130.2440576, 102.3208280), "closed-base"))
        states = ("petal-back", "closed-base", "final-front", "final-rear")
        panels = {p.id: p.polygon for p in CRANE.panels}
        for material, (x, y), expected in patches:
            square = rectangle((x - .2, y - .2, x + .2, y + .2))
            self.assertTrue(contains(panels[material], square))
            for view in states if material in ("m053", "m068") else states[2:]:
                with self.subTest(material=material, view=view):
                    fraction = self._visible_fraction(material, square, view)
                    self.assertAlmostEqual(fraction, float(view == expected), places=9)

    def _visible_fraction(self, material: str, shape: Polygon, view: str) -> float:
        scene = CRANE.surfaces(view)
        carrier = next(surface for surface in scene if surface.panel == material)
        if carrier.depth is None or not carrier.print_visible:
            return 0.0
        masks = tuple(opaque for surface in scene if surface.panel != material
                      and (opaque := surface.opaque_projection()) is not None)
        return projected_visible_fraction(carrier.projection.polygon(shape), carrier.depth,
                                          carrier.layer, masks, CRANE.view_bounds)

    def test_ink_follows_the_original_material_with_the_same_opaque_scene(self):
        # Literal 0.4 mm squares on distinct U atoms. In the same geometric
        # scene moving one color from m053 to m068 must switch the checkpoint
        # where the color is visible; the scene and palette do not change.
        color = "#e53935"
        for x, y, visible_at in (
            (52.5048, 170.963, "petal-back"),
            (130.2440576, 102.3208280, "closed-base"),
        ):
            ink = (Paint(color, rectangle((x - .2, y - .2, x + .2, y + .2))),)
            for state in ("petal-back", "closed-base"):
                with self.subTest(visible_at=visible_at, state=state):
                    patches = projected_paint(CRANE, ink, state).get(color, ())
                    self.assertAlmostEqual(sum(map(area, patches)), 0.16 if state == visible_at else 0.0, places=9)

    def test_public_atlas_contains_precomposed_checkpoints_and_explicit_wing_lift(self):
        spec = CRANE.public_fold_spec()
        self.assertEqual([stage["step"] for stage in spec["stages"]], [5, 8, 11])
        self.assertEqual([group["step"] for group in spec["sequence"]], list(range(1, 13)))
        self.assertTrue(all(set(group) == {"step", "label", "parts"} for group in spec["sequence"]))
        for stage in spec["stages"]:
            self.assertEqual(len(stage["material"]), 144)
            self.assertTrue(all(len(entry["affine"]) == 6 and type(entry["layer"]) is int
                                for entry in stage["material"]))
        ids = [atom["id"] for atom in spec["atoms"]]
        self.assertEqual(ids, [panel.id for panel in CRANE.panels])
        self.assertEqual(spec["wing_lift"]["angles_degrees"], {"A": -100, "C": 100})
        self.assertAlmostEqual(spec["wing_lift"]["hinge_y_folded"], sqrt(1 / 8), places=11)
        self.assertEqual(spec["views"]["final-rear"]["camera"]["x_axis"], [-1, 0, 0])
        self.assertLess(len(json.dumps(spec, separators=(",", ":")).encode()), 100 * 1024)
        spec["atoms"].clear()
        self.assertEqual(len(CRANE.public_fold_spec()["atoms"]), 144)
        with self.assertRaises(ValueError):
            CRANE.surfaces("does-not-exist")
