"""Independent V0 evidence: literal SVGs, hand arithmetic, and a box-area oracle."""

from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import random
import unittest
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.geometry import area, intersection, validate_template, visible_fraction
from spatial_harness_bench.paperfold.model import Instance, Requirement
from spatial_harness_bench.paperfold.svg import Rect
from spatial_harness_bench.paperfold.template import Affine, FoldState, Panel, Pose, Template, area_depths, area_template, contrast_depths, contrast_template, edge_depths, edge_template
from spatial_harness_bench.paperfold.verifier import evaluate, verify


FIXTURES = Path(__file__).parent / "fixtures" / "paperfold"
ROLES = ("origin", "x-tip", "y-tip")
MANUAL_COLORS = {
    "mark-a": ("#e53935", "#43a047", "#1e88e5"),
    "mark-b": ("#8e24aa", "#00acc1", "#fb8c00"),
}


def read_fixture(task):
    root = FIXTURES / task
    spec = json.loads((root / "task.json").read_bytes())
    answer = (root / "answer.svg").read_bytes()
    expected = json.loads((root / "expected.json").read_bytes())
    requirements = tuple(
        Requirement(**{name: tuple(value) if isinstance(value, list) else value for name, value in item.items()})
        for item in spec["requirements"]
    )
    return Instance(spec["task"], spec["seed"], requirements), answer, expected


def ordered(roles):
    return [roles[key] for key in ROLES]


def rectangle(bounds):
    x0, y0, x1, y1 = bounds
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def box_intersection(*boxes):
    """Analytic intersection of rectangles, not a polygon clipping operation."""
    return max(0, min(b[2] for b in boxes) - max(b[0] for b in boxes)) * max(
        0, min(b[3] for b in boxes) - max(b[1] for b in boxes)
    )


def box_visibility(tile, frame, masks):
    visible = box_intersection(tile, frame)
    for size in range(1, len(masks) + 1):
        visible += (-1) ** size * sum(
            box_intersection(tile, frame, *subset) for subset in combinations(masks, size)
        )
    return visible / box_intersection(tile)


def printed(centers):
    return {role: Rect(x - 0.5, y - 0.5, 1, 1) for role, (x, y) in zip(ROLES, centers, strict=True)}


def observe(verdict, marker, state):
    return next(item for item in verdict.observations if (item.marker, item.state) == (marker, state))


def changed(answer, old, new):
    """A precise edit to hand-authored input; fail if the intended bytes drift."""
    assert answer.count(old) == 1, old
    return answer.replace(old, new)


def rectangular_layers(mask):
    """A folded lower panel framed in V under an upper panel that never folds."""
    lower = Panel("lower", rectangle((0, -6, 6, 0)), ((0, 0), (6, 0)))
    upper = Panel("upper", rectangle(mask))
    return Template(
        "typed-rectangles",
        (lower, upper),
        (FoldState("closed", (Pose("lower", 180), Pose("upper", 0))),),
        Affine(),
        (0, -6, 6, 6),
        (0, 0, 6, 6),
    )


class TestPaperfoldOracles(unittest.TestCase):
    def assert_manual_fold(self, task):
        instance, answer, expected = read_fixture(task)
        for group in ET.fromstring(answer):
            marker = group.attrib["id"]
            centers = {
                node.attrib["fill"]: [
                    float(node.attrib["x"]) + float(node.attrib["width"]) / 2,
                    float(node.attrib["y"]) + float(node.attrib["height"]) / 2,
                ]
                for node in group
            }
            self.assertEqual(
                [centers[color] for color in MANUAL_COLORS[marker]], expected[marker]["unfolded_centers"]
            )
        verdict = verify(instance, answer)
        self.assertTrue(verdict.passed, verdict.as_dict())
        self.assertEqual(len(verdict.observations), len(instance.requirements))
        for requirement in instance.requirements:
            record = observe(verdict, requirement.marker, requirement.state)
            marker = expected[requirement.marker]
            state = marker[requirement.state]
            self.assertEqual(record.panel, marker["panel"])
            self.assertEqual(record.print_visible, state["print_side"])
            self.assertEqual(ordered(record.centers), [tuple(p) for p in state["centers"]])
            self.assertEqual(ordered(record.visible_fractions), state["visible_fractions"])
            self.assertEqual(record.allowed_visible_fraction, (0.99, 1.0) if requirement.visible else (0.0, 0.01))
            if requirement.visible:
                self.assertEqual(record.position_error, 0)
                self.assertEqual(record.axis_errors, {"x": 0, "y": 0})
                self.assertEqual(record.chirality, 1)
        return verdict

    def test_pf01_manual_fold(self):
        self.assert_manual_fold("pf01")

    def test_pf02_manual_fold(self):
        verdict = self.assert_manual_fold("pf02")
        self.assertIn("top", observe(verdict, "mark-b", "closed").occluders)
        self.assertNotIn("top", observe(verdict, "mark-b", "open").occluders)

    def test_fixed_envelope_surface_projection_and_side(self):
        # Probes are distinctly off the hinge midpoints. In particular x=14 along
        # the bottom hinge cannot move under folding about the line y=70;
        # y=101 must be measured relative to 70, not the chart origin.
        instance, _, _ = read_fixture("pf01")
        expected = {
            "base": ((21, 27), (79, 27), (79, 27), False, False),
            "left": ((-17, 26), (83, 26), (83, 26), True, True),
            "right": ((118, 26), (18, 26), (18, 26), True, True),
            "bottom": ((14, 101), (86, 39), (86, 39), True, True),
            "top": ((23, -32), (77, 32), (77, -32), True, False),
        }
        for index, state in enumerate(("closed", "open")):
            surfaces = instance.template.surfaces(state)
            self.assertEqual([surface.panel for surface in surfaces], list(expected))
            for surface in surfaces:
                source, *values = expected[surface.panel]
                self.assertEqual(surface.projection.point(source), values[index])
                self.assertEqual(surface.print_visible, values[2 + index])
        bottom = instance.template.surfaces("closed")[3]
        self.assertEqual(bottom.projection.point((14, 70)), (86, 70))

    def test_edge_template_retains_both_unequal_tip_depths(self):
        for center in (33, 34, 51, 52):
            for half in (18, 19, 20, 21):
                for sign in (-1, 1):
                    left, right = center - sign * half, center + sign * half
                    with self.subTest(left=left, right=right):
                        template = edge_template(left, right)
                        validate_template(template)
                        closed = template.surfaces("closed")[-1]
                        opened = template.surfaces("open")[-1]
                        # Hand-derived: fold about U y=0, then reflect the camera's x.
                        self.assertEqual(closed.polygon[-2:], ((15, left), (85, right)))
                        self.assertEqual(opened.polygon[-2:], ((15, -left), (85, -right)))
                        self.assertEqual(edge_depths(template), (left, right))

    def test_area_template_retains_narrow_steep_tip(self):
        for center in (44, 45, 46):
            for half in (24, 25, 26, 27):
                for sign in (-1, 1):
                    left, right = center - sign * half, center + sign * half
                    with self.subTest(left=left, right=right):
                        template = area_template(left, right)
                        validate_template(template)
                        closed = template.surfaces("closed")[-1]
                        opened = template.surfaces("open")[-1]
                        self.assertEqual(closed.polygon[-2:], ((22, left), (78, right)))
                        self.assertEqual(opened.polygon[-2:], ((22, -left), (78, -right)))
                        self.assertEqual(area_depths(template), (left, right))

    def test_contrast_template_materials_and_projection(self):
        for centers, spans in (((41, 43, 45), (2, 3, 4, 5)), ((58, 59, 60), (28, 29))):
            for center, half, sign in ((c, h, sg) for c in centers for h in spans for sg in (-1, 1)):
                left, right = center - sign * half, center + sign * half
                with self.subTest(left=left, right=right):
                    template = contrast_template(left, right)
                    validate_template(template)
                    closed = template.surfaces("closed")[-1]
                    opened = template.surfaces("open")[-1]
                    self.assertEqual(closed.polygon[-2:], ((22, left), (78, right)))
                    self.assertEqual(opened.polygon[-2:], ((22, -left), (78, -right)))
                    self.assertEqual(template.print_bounds, (-30, -90, 130, 112))
                    self.assertEqual(contrast_depths(template), (left, right))

    def test_template_material_panels_have_expected_areas_and_no_interior_overlap(self):
        instance, _, _ = read_fixture("pf01")
        by_panel = {panel.id: panel for panel in instance.template.panels}
        # Rectangular base, and trapezoid areas = mean of parallel sides * height.
        expected = {
            "base": (100 * 70, None),
            "left": ((46 + 34) / 2 * 30, ((0, 12), (0, 58))),
            "right": ((46 + 34) / 2 * 30, ((100, 12), (100, 58))),
            "bottom": ((90 + 70) / 2 * 42, ((5, 70), (95, 70))),
            "top": ((90 + 70) / 2 * 42, ((5, 0), (95, 0))),
        }
        self.assertEqual(set(by_panel), set(expected))
        for name, (size, hinge) in expected.items():
            panel = by_panel[name]
            self.assertAlmostEqual(area(panel.polygon), size)
            self.assertAlmostEqual(area(tuple(reversed(panel.polygon))), size)
            self.assertEqual(panel.hinge, hinge)
        for a, b in combinations(by_panel.values(), 2):
            self.assertAlmostEqual(area(intersection(a.polygon, b.polygon)), 0.0)

    def test_rectangular_mask_union(self):
        tile = frame = (0, 0, 10, 10)
        masks = ((0, 0, 6, 10), (4, 0, 8, 10))
        self.assertEqual(box_visibility(tile, frame, masks), 0.2)
        for order in (masks, masks[::-1]):
            self.assertAlmostEqual(visible_fraction(rectangle(tile), tuple(map(rectangle, order)), frame), 0.2)

    def test_analytic_visibility_for_diagonal_masks(self):
        frame = (0, 0, 1, 1)
        square = ((0, 0), (1, 0), (1, 1), (0, 1))
        descending = ((0, 0), (1, 0), (0, 1))
        ascending = ((0, 0), (1, 0), (1, 1))
        corner = ((0, 0), (0.2, 0), (0, 0.1))
        controls = (
            ((descending,), 0.5),  # half the unit square
            ((descending, ascending), 0.25),  # both halves share the triangle of base 1 and height 1/2
            ((corner,), 0.99),  # a right triangle of area (0.2 * 0.1) / 2 = 1/100
        )
        for masks, visible in controls:
            with self.subTest(masks=masks):
                self.assertAlmostEqual(visible_fraction(square, masks, frame), visible, places=12)
                self.assertAlmostEqual(visible_fraction(square, masks[::-1], frame), visible, places=12)

    def test_visibility_oracle_with_frame_contacts_and_overlapping_masks(self):
        tile = (0, 0, 10, 10)
        controls = (
            (tile, (), 1),
            (tile, ((10, 0, 11, 10), (10, 10, 11, 11)), 1),  # edge and point
            (tile, (tile, tile), 0),  # identical masks
            ((0, 0, 5, 10), (), 0.5),  # original tile remains denominator
            ((0, 0, 5, 10), ((6, -1, 9, 11),), 0.5),  # a mask only beyond frame
            ((10, 0, 11, 10), (), 0),
        )
        for frame, masks, expected in controls:
            with self.subTest(frame=frame, masks=masks):
                self.assertEqual(box_visibility(tile, frame, masks), expected)
                self.assertAlmostEqual(
                    visible_fraction(rectangle(tile), tuple(map(rectangle, masks)), frame), expected
                )
        rng = random.Random(20261130)

        def sample_box():
            x0, x1 = sorted(rng.sample(range(-4, 15), 2))
            y0, y1 = sorted(rng.sample(range(-4, 15), 2))
            return x0, y0, x1, y1

        for n in range(40):
            frame, masks = sample_box(), tuple(sample_box() for _ in range(n % 5))
            with self.subTest(frame=frame, masks=masks):
                self.assertAlmostEqual(
                    visible_fraction(rectangle(tile), tuple(map(rectangle, masks)), frame),
                    box_visibility(tile, frame, masks),
                )

    def test_nonprinting_in_frame_panel_is_still_opaque(self):
        template = rectangular_layers((0, 0, 6, 6))
        lower = printed(((2, -2), (4, -2), (2, -4)))
        requirement = Requirement("mark-a", "closed", True, (2, 2), (2, 0), (0, 2))
        instance = Instance("pf01", 0, (requirement,), template)
        verdict = evaluate(instance, {"mark-a": lower})
        observation = observe(verdict, "mark-a", "closed")
        self.assertTrue(observation.print_visible)
        self.assertEqual(observation.occluders, ("upper",))
        self.assertEqual(ordered(observation.visible_fractions), [0, 0, 0])
        self.assertEqual(set(verdict.codes), {"occluded"})
        uncovered = replace(template, states=(FoldState("closed", (Pose("lower", 180),)),))
        self.assertTrue(evaluate(replace(instance, template=uncovered), {"mark-a": lower}).passed)

    def test_correct_geometry_on_wrong_side_in_frame(self):
        _, source, _ = read_fixture("pf01")
        # The base has the target coordinates and no opaque masks here: at
        # y=4.5..7.5, folded top starts to the right of x=6 and side flaps
        # start below y=12. This isolates backing orientation, not clipping.
        source = changed(source, b'x="57.5" y="-15.5"', b'x="97.5" y="4.5"')
        source = changed(source, b'x="55.5" y="-15.5"', b'x="95.5" y="4.5"')
        source = changed(source, b'x="57.5" y="-17.5"', b'x="97.5" y="6.5"')
        target = Requirement("mark-a", "closed", True, (2, 5), (2, 0), (0, 2))
        verdict = verify(Instance("pf01", 0, (target,)), source)
        observation = observe(verdict, "mark-a", "closed")
        self.assertEqual(observation.panel, "base")
        self.assertEqual(observation.occluders, ())
        self.assertFalse(observation.print_visible)
        self.assertEqual(ordered(observation.centers), [(2, 5), (4, 5), (2, 7)])
        self.assertEqual(ordered(observation.visible_fractions), [0, 0, 0])
        self.assertIn("wrong_side", verdict.codes)
        self.assertTrue(verdict.checks["position_correct"])
        self.assertTrue(verdict.checks["orientation_correct"])

    def test_visibility_boundaries_are_inclusive_for_each_tile(self):
        markers = {"mark-a": printed(((2, -2), (4, -2), (2, -4)))}
        tile, frame = (1.5, 3.5, 2.5, 4.5), (0, 0, 6, 6)
        for visible, fraction, accepted in (
            (True, 0.9899, False), (True, 0.99, True), (True, 0.9901, True),
            (False, 0.0099, True), (False, 0.01, True), (False, 0.0101, False),
        ):
            with self.subTest(visible=visible, fraction=fraction):
                if visible:
                    mask = (0, 3.5 + fraction, 6, 6)
                    requirement = Requirement("mark-a", "closed", True, (2, 2), (2, 0), (0, 2))
                else:
                    mask = (0, 0, 6, 4.5 - fraction)
                    requirement = Requirement("mark-a", "closed", False)
                template = rectangular_layers(mask)
                verdict = evaluate(Instance("pf01", 0, (requirement,), template), markers)
                measured = observe(verdict, "mark-a", "closed").visible_fractions
                self.assertAlmostEqual(box_visibility(tile, frame, (mask,)), fraction)
                self.assertEqual(measured["origin"], 1 if visible else 0)
                self.assertAlmostEqual(measured["y-tip"], fraction)
                self.assertEqual(measured["x-tip"], 1 if visible else 0)
                self.assertEqual(verdict.passed, accepted, verdict.as_dict())
                self.assertEqual(set(verdict.codes), set() if accepted else {
                    "occluded" if visible else "visible_when_hidden"
                })

    def test_mirror_and_y_only_error_have_fixed_anchor(self):
        instance, source, _ = read_fixture("pf01")
        mirror = changed(source, b'x="55.5"', b'x="59.5"')
        verdict = verify(instance, mirror)
        self.assertEqual(set(verdict.codes), {"wrong_orientation", "mirrored"})
        observation = observe(verdict, "mark-a", "closed")
        self.assertEqual(ordered(observation.centers), [(42, 15), (40, 15), (42, 17)])
        self.assertTrue(verdict.checks["position_correct"])

        y_only = changed(source, b'x="57.5" y="-17.5"', b'x="57.0" y="-17.5"')
        verdict = verify(instance, y_only)
        self.assertEqual(set(verdict.codes), {"wrong_orientation"})
        observation = observe(verdict, "mark-a", "closed")
        self.assertEqual(ordered(observation.centers), [(42, 15), (44, 15), (42.5, 17)])
        self.assertTrue(verdict.checks["chirality_correct"])

    def test_position_and_axis_tolerances_are_componentwise_and_inclusive(self):
        instance, source, _ = read_fixture("pf01")
        for dx, accepted in ((0.0999, True), (0.10, True), (0.1001, False)):
            with self.subTest(delta=dx):
                # Change both anchor components by dx, so a radial tolerance
                # would reject some legal answers. Leave both axes exact.
                shifted = source.replace(b'x="57.5"', f'x="{57.5 - dx:.4f}"'.encode())
                shifted = changed(shifted, b'x="55.5"', f'x="{55.5 - dx:.4f}"'.encode())
                shifted = shifted.replace(b'y="-15.5"', f'y="{-15.5 - dx:.4f}"'.encode())
                shifted = changed(shifted, b'y="-17.5"', f'y="{-17.5 - dx:.4f}"'.encode())
                verdict = verify(instance, shifted)
                self.assertEqual(verdict.passed, accepted, verdict.as_dict())
                self.assertEqual(set(verdict.codes), set() if accepted else {"wrong_position"})
                self.assertAlmostEqual(observe(verdict, "mark-a", "closed").centers["origin"][0], 42 + dx)

                skewed = changed(source, b'x="55.5" y="-15.5"', f'x="{55.5 - dx:.4f}" y="{-15.5 - dx:.4f}"'.encode())
                verdict = verify(instance, skewed)
                self.assertEqual(verdict.passed, accepted, verdict.as_dict())
                self.assertEqual(set(verdict.codes), set() if accepted else {"wrong_orientation"})

    def test_pf02_closed_only_witness(self):
        instance, source, _ = read_fixture("pf02")
        shifted = changed(source, b'x="37.5" y="104.5"', b'x="33.5" y="104.5"')
        shifted = changed(shifted, b'x="35.5" y="104.5"', b'x="31.5" y="104.5"')
        shifted = changed(shifted, b'x="37.5" y="102.5"', b'x="33.5" y="102.5"')
        closed_only = replace(instance, requirements=tuple(r for r in instance.requirements if r.state == "closed"))
        self.assertTrue(verify(closed_only, shifted).passed)
        verdict = verify(instance, shifted)
        self.assertEqual(set(verdict.codes), {"wrong_position"})
        self.assertEqual(observe(verdict, "mark-b", "open").centers["origin"], (66, 35))
        self.assertEqual(ordered(observe(verdict, "mark-b", "closed").visible_fractions), [0, 0, 0])
        self.assertEqual(ordered(observe(verdict, "mark-b", "open").visible_fractions), [1, 1, 1])

    def test_same_goal_on_wrong_layer_is_occluded(self):
        instance, source, _ = read_fixture("pf02")
        instance = replace(instance, task="pf01", requirements=(instance.requirements[0],))
        source = source.split(b'  <g id="mark-b">')[0] + b"</svg>"
        source = source.replace(b'y="-35.5"', b'y="104.5"').replace(b'y="-37.5"', b'y="102.5"')
        verdict = verify(instance, source)
        self.assertEqual(set(verdict.codes), {"occluded"})
        observation = observe(verdict, "mark-a", "closed")
        self.assertEqual(observation.panel, "bottom")
        self.assertTrue(observation.print_visible)
        self.assertEqual(ordered(observation.centers), [(38, 35), (40, 35), (38, 37)])
        self.assertEqual(ordered(observation.visible_fractions), [0, 0, 0])

    def test_full_tile_polygon_must_be_inside_one_panel(self):
        instance, _, _ = read_fixture("pf01")
        for centers, code, witness in (
            (((8, -39), (10, -39), (8, -37)), "outside_panel", "outside trapezoid, inside its bounding box"),
            (((15, -41), (17, -41), (15, -39)), "outside_panel", "all centers inside but origin corner outside"),
            (((35, -0.25), (37, -0.25), (35, -2.25)), "crosses_hinge", "origin and x-tip straddle the hinge"),
        ):
            with self.subTest(witness=witness):
                (x, y), _, (yx, yy) = centers
                target = Requirement("mark-a", "closed", True, (100 - x, -y), (-2, 0), (x - yx, y - yy))
                verdict = evaluate(replace(instance, requirements=(target,)), {"mark-a": printed(centers)})
                self.assertFalse(verdict.passed)
                self.assertFalse(verdict.checks["geometry_valid"])
                self.assertEqual(set(verdict.codes), {code})

        # A half-millimeter inset along x puts even the outer corners on paper.
        inside = ((15.5, -41), (17.5, -41), (15.5, -39))
        target = Requirement("mark-a", "closed", True, (84.5, 41), (-2, 0), (0, -2))
        self.assertTrue(evaluate(replace(instance, requirements=(target,)), {"mark-a": printed(inside)}).passed)

    def test_pf02_rejects_static_panel_substitutions(self):
        instance, _, expected = read_fixture("pf02")
        for a, b, x_axis, y_axis in (
            ((38, 35), (62, 35), (2, 0), (0, 2)),
            ((45, 34), (55, 37), (0, 2), (-2, 0)),
        ):
            requirements = tuple(
                replace(r, anchor=a if r.marker == "mark-a" else b, x_axis=x_axis, y_axis=y_axis)
                if r.visible else r
                for r in instance.requirements
            )
            configured = replace(instance, requirements=requirements)
            for requirement in (r for r in requirements if r.visible):
                marker, state = requirement.marker, requirement.state
                x, y = requirement.anchor
                dx, dy = x_axis
                ux, uy = y_axis
                goals = ((x, y), (x + dx, y + dy), (x + ux, y + uy))
                # Hand-derived material-chart preimages of target V coordinates.
                alternatives = {
                    "base": lambda x, y: (100 - x, y),
                    "left": lambda x, y: (x - 100, y),
                    "right": lambda x, y: (x + 100, y),
                    "bottom": lambda x, y: (100 - x, 140 - y),
                    "top": lambda x, y: (100 - x, -y if state == "closed" else y),
                }
                accepted_panel = expected[marker]["panel"]
                for panel, inverse in alternatives.items():
                    with self.subTest(a=a, b=b, marker=marker, panel=panel):
                        markers = {
                            "mark-a": printed(tuple((100 - x, -y) for x, y in
                                                    (a, (a[0] + dx, a[1] + dy), (a[0] + ux, a[1] + uy)))),
                            "mark-b": printed(tuple((100 - x, 140 - y) for x, y in
                                                    (b, (b[0] + dx, b[1] + dy), (b[0] + ux, b[1] + uy)))),
                        }
                        markers[marker] = printed(tuple(inverse(*p) for p in goals))
                        verdict = evaluate(configured, markers)
                        self.assertEqual(verdict.passed, panel == accepted_panel, verdict.as_dict())

    def test_equivalent_svg_orders_and_number_spellings(self):
        instance, source, _ = read_fixture("pf02")
        lines = source.splitlines()
        equivalent = (
            b'<svg height="154mm" viewBox="-30,-42,160,154" width="160mm" xmlns="http://www.w3.org/2000/svg">\n'
            + b"\n".join([lines[6], *reversed(lines[7:10]), lines[10], lines[1], *reversed(lines[2:5]), lines[5]])
            + b"\n</svg>\n"
        )
        equivalent = changed(
            equivalent,
            b'<rect x="37.5" y="104.5" width="1" height="1" fill="#8e24aa"/>',
            b'<rect fill="#8E24AA" height="1.00" width="1.0" y="104.50" x="37.50"/>',
        )
        control = verify(instance, source)
        candidate = verify(instance, equivalent)
        self.assertTrue(control.passed, control.as_dict())
        self.assertTrue(candidate.passed, candidate.as_dict())
        self.assertEqual(candidate.as_dict(), control.as_dict())

    def test_nested_and_composed_svg_transforms_are_explicitly_unsupported(self):
        instance, flat, _ = read_fixture("pf01")
        self.assertTrue(verify(instance, flat).passed)
        translated = flat.replace(b'x="57.5"', b'x="47.5"')
        translated = changed(translated, b'x="55.5"', b'x="45.5"')
        composed = changed(translated, b'<g id="mark-a">', b'<g id="mark-a" transform="matrix(1 0 0 1 10 0)">')
        nested = changed(translated, b'<g id="mark-a">', b'<g id="mark-a" transform="translate(12)"><g transform="translate(-2)">')
        nested = changed(nested, b"</g>", b"</g></g>")
        for candidate in (nested, composed):
            with self.subTest(candidate=candidate):
                self.assertEqual(set(verify(instance, candidate).codes), {"unsupported_svg"})

    def test_typed_reframing_preserves_pass_fail_and_observations(self):
        instance, _, expected = read_fixture("pf02")
        # Small, nonzero positional and angular errors in an accepted answer.
        target_a = ((62.0625, -35), (60.125, -35), (62.0625, -37))
        invalid_y = ((62.0625, -35), (60.125, -35), (62.3125, -37))

        reframings = (
            ("independent translations", (1, 1, 13, -21), (1, 1, -39, 11), False),
            ("scale", (4, 4, 0, 0), (4, 4, 0, 0), False),
            ("rename panels", (1, 1, 0, 0), (1, 1, 0, 0), True),
            ("reflect both charts", (-1, 1, 120, 0), (-1, 1, 80, 0), False),
        )

        for valid, a in ((True, target_a), (False, invalid_y)):
            markers = {
                "mark-a": printed(a),
                "mark-b": printed(expected["mark-b"]["unfolded_centers"]),
            }
            control = evaluate(instance, markers)
            self.assertEqual(control.passed, valid, control.as_dict())
            self.assertEqual(set(control.codes), set() if valid else {"wrong_orientation"})
            for label, print_chart, view_chart, rename in reframings:
                with self.subTest(valid=valid, frame=label):
                    reframed, reframed_markers, panel_ids, scale = reframe_and_rename(
                        instance, markers, print_chart, view_chart, rename
                    )
                    verdict = evaluate(reframed, reframed_markers)
                    self.assertEqual(verdict.passed, valid, verdict.as_dict())
                    self.assertEqual(verdict.codes, control.codes)
                    self.assertEqual(verdict.checks, control.checks)
                    self.assertEqual(len(verdict.observations), len(control.observations))
                    for before, after in zip(control.observations, verdict.observations, strict=True):
                        self.assertEqual((after.marker, after.state), (before.marker, before.state))
                        self.assertEqual(after.panel, panel_ids[before.panel])
                        self.assertEqual(after.occluders, tuple(panel_ids[name] for name in before.occluders))
                        self.assertEqual(after.print_visible, before.print_visible)
                        self.assertEqual(after.visible_fractions, before.visible_fractions)
                        self.assertEqual(
                            after.centers, {role: chart_point(view_chart, p) for role, p in before.centers.items()}
                        )
                        if before.position_error is not None:
                            sign = -1 if view_chart[0] < 0 else 1
                            self.assertEqual(after.chirality, sign * before.chirality)
                            self.assertEqual(after.target_chirality, sign * before.target_chirality)
                            self.assertAlmostEqual(after.position_error, scale * before.position_error)
                            self.assertEqual(
                                after.axis_errors, {key: scale * error for key, error in before.axis_errors.items()}
                            )


def chart_point(chart, point, *, displacement=False):
    sx, sy, dx, dy = chart
    x, y = point
    return (sx * x, sy * y) if displacement else (sx * x + dx, sy * y + dy)


def chart_bounds(chart, bounds):
    a, b = (chart_point(chart, p) for p in (bounds[:2], bounds[2:]))
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def reframe_and_rename(instance, markers, print_chart, view_chart, rename):
    ux, uy, udx, udy = print_chart
    vx, vy, vdx, vdy = view_chart
    template = instance.template
    ids = {panel.id: f"renamed-{i}" if rename else panel.id for i, panel in enumerate(template.panels)}

    # Expand T_V(M(T_U^-1(x,y))) by hand for M(u,v)=(100-u,v).
    # Do not reuse the production Affine.compose or Affine.inverse.
    camera = Affine(a=-vx / ux, d=vy / uy, tx=vdx + vx * (100 + udx / ux), ty=vdy - vy * udy / uy)
    template = replace(
        template,
        panels=tuple(
            Panel(ids[p.id], tuple(chart_point(print_chart, xy) for xy in p.polygon),
                  tuple(chart_point(print_chart, xy) for xy in p.hinge) if p.hinge else None)
            for p in template.panels
        ),
        states=tuple(
            FoldState(state.id, tuple(Pose(ids[pose.panel], pose.angle) for pose in state.poses))
            for state in template.states
        ),
        camera=camera,
        print_bounds=chart_bounds(print_chart, template.print_bounds),
        view_bounds=chart_bounds(view_chart, template.view_bounds),
    )
    requirements = tuple(
        replace(requirement, anchor=chart_point(view_chart, requirement.anchor),
                x_axis=chart_point(view_chart, requirement.x_axis, displacement=True),
                y_axis=chart_point(view_chart, requirement.y_axis, displacement=True))
        if requirement.visible else requirement
        for requirement in instance.requirements
    )
    scale = abs(ux)
    tol = instance.tolerances
    tolerances = replace(tol, tile_size=scale * tol.tile_size, tile_tolerance=scale * tol.tile_tolerance,
                         position=scale * tol.position, axis=scale * tol.axis, containment=scale * tol.containment)

    def reframe_tile(tile):
        x0, y0, x1, y1 = chart_bounds(print_chart, (tile.x, tile.y, tile.x + tile.width, tile.y + tile.height))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    reframed_markers = {
        marker: {role: reframe_tile(tile) for role, tile in tiles.items()}
        for marker, tiles in markers.items()
    }
    return replace(instance, template=template, requirements=requirements, tolerances=tolerances), reframed_markers, ids, scale
