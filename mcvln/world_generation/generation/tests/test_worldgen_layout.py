import json
import random
import unittest
from itertools import combinations, product

from utils.config import DEFAULT_OUTPUT
from mc_template.classifier import worldgen_templates
from generation.geometry import overlaps
from generation.layout import layout
from generation.sampler import sample
from generation.spec import DISTRICT_LAYOUTS, STYLES, TOPOLOGIES, WorldSpec


@unittest.skipUnless((DEFAULT_OUTPUT / "worldgen_templates.json").exists(), "requires a template index")
class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads((DEFAULT_OUTPUT / "worldgen_templates.json").read_text(encoding="utf-8"))

    def draw(self, **opts):
        spec = WorldSpec(output_dir="unused", **opts)
        rng = random.Random(spec.seed)
        topology, _, picks = sample(spec, self.records, rng)
        return layout(spec, topology, picks, rng)

    def test_quota(self):
        quota = {"house": 5, "library": 1, "smith": 1, "watchtower": 1, "windmill": 1}
        buildings, _, _ = self.draw(seed=12, building_count=1, quota=quota, theme="single_style")
        for key, count in quota.items():
            matched = [b for b in buildings if key in b["keywords"]]
            self.assertEqual(len(matched), count)
            if key == "house":
                self.assertTrue(all(b["subcategory"] == "house" for b in matched))
        buildings, _, _ = self.draw(seed=34, building_count=3, quota={"igloo": 3}, topology="crossroads")
        self.assertEqual(len({b["rotation"] for b in buildings if "igloo" in b["keywords"]}), 3)
        with self.assertRaisesRegex(ValueError, "missing-keyword"):
            self.draw(seed=1, quota={"missing-keyword": 1})

    def test_expanded_library(self):
        templates = json.loads((DEFAULT_OUTPUT / "templates.json").read_bytes())
        derived = worldgen_templates(templates)
        self.assertEqual(len(derived), len(self.records))
        for expected, stored in zip(derived, self.records):
            self.assertEqual(expected, stored, stored["template_id"])
        self.assertEqual(len({frozenset(r) for r in self.records}), 1)
        for theme in ("frontier_abandoned", "landmark_expedition"):
            buildings, _, _ = self.draw(seed=42, building_count=8, theme=theme,
                                        quota={"watchtower": 1, "windmill": 1})
            windmill = next(b for b in buildings if "windmill" in b["keywords"])
            self.assertEqual(windmill["name_en"], "windmill")
            self.assertIn("windmill", windmill["building_ref"])

    def test_legacy_quota_and_regular_pool(self):
        # A single large ship can need more room than a normal one-block grid.
        buildings, _, _ = self.draw(seed=0, building_count=1, quota={"mast": 1})
        self.assertTrue(any("mast" in b["keywords"] for b in buildings))
        for seed in range(10):
            spec = WorldSpec(seed=seed, theme="landmark_expedition", quota={"house": 6})
            _, _, picks = sample(spec, self.records, random.Random(seed))
            for p in picks:
                self.assertFalse(p.record["abandoned"])
                self.assertNotIn(p.record["category"], ("ruined_portal", "shipwreck"))
                self.assertNotEqual(p.record["structure_kind"], "camp_component")

    def test_frontier_requires_abandoned_building(self):
        for style in STYLES:
            for quota in ({}, {"house": 1}):
                spec = WorldSpec(style=style, building_count=1, theme="frontier_abandoned", quota=quota)
                _, _, picks = sample(spec, self.records, random.Random(0))
                self.assertTrue(any(p.record["abandoned"] and p.record["style"] == style for p in picks))
        with self.assertRaisesRegex(ValueError, "quota"):
            self.draw(seed=0, building_count=1, theme="frontier_abandoned", quota={"windmill": 1})
        reduced = [r for r in self.records if not r["abandoned"]]
        with self.assertRaisesRegex(ValueError, "frontier_abandoned"):
            sample(WorldSpec(theme="frontier_abandoned"), reduced, random.Random(0))
        for seed in range(20):
            _, theme, _ = sample(WorldSpec(theme="auto", building_count=3), reduced, random.Random(seed))
            self.assertNotEqual(theme, "frontier_abandoned")

    def test_seeded_district_layout(self):
        modes = {WorldSpec(output_dir="unused", seed=i).district_layout for i in range(100)}
        self.assertEqual(modes, set(DISTRICT_LAYOUTS))
        self.assertEqual(modes, {"rural_west", "rural_east", "rural_north", "rural_south",
                                 "rural_center", "urban_center"})
        with self.assertRaisesRegex(ValueError, "district_layout"):
            WorldSpec(output_dir="unused", district_layout="diagonal")
        opts = dict(seed=42, building_count=6, quota={"house": 2, "windmill": 2})
        chosen = WorldSpec(output_dir="unused", **opts).district_layout
        self.assertEqual(self.draw(**opts), self.draw(**opts, district_layout=chosen))

    def assert_district_clearance(self, buildings, mode):
        regions = {"rural": [], "urban": []}
        for b in buildings:
            expected = "urban" if b["template_id"].startswith("mcvln:") else "rural"
            self.assertEqual(b["district"], expected)
            regions[expected].append(b["footprint_xz"])
        rural, urban = regions["rural"], regions["urban"]
        if mode.endswith("_center"):
            inner, outer = (rural, urban) if mode == "rural_center" else (urban, rural)

            # A box can straddle either axis, so its nearest point need not be a corner.
            def nearest_radius(box):
                xmin, zmin = box["min"]
                xmax, zmax = box["max"]
                return max(0, xmin, zmin, -xmax, -zmax)

            farthest = max(abs(v) for box in inner for v in box["min"] + box["max"])
            nearest = min(map(nearest_radius, outer))
            self.assertGreaterEqual(nearest - farthest, 8)
        else:
            axis = 0 if mode in ("rural_west", "rural_east") else 1
            low, high = (rural, urban) if mode in ("rural_west", "rural_north") else (urban, rural)
            self.assertGreaterEqual(min(b["min"][axis] for b in high) - max(b["max"][axis] for b in low), 8)

    def test_separate_districts(self):
        # Include explicit props, the village center and an urban landmark.
        quota = {"town_center": 1, "house": 2, "clock_tower": 1, "windmill": 2,
                 "decoration": 1, "park_bench": 1}
        for topology, mode in product((*TOPOLOGIES, "auto"), DISTRICT_LAYOUTS):
            with self.subTest(topology=topology, district_layout=mode):
                buildings, roads, spawn = self.draw(seed=42, topology=topology, building_count=24,
                                                    style="plains", theme="mixed_style", quota=quota,
                                                    district_layout=mode)
                self.assert_district_clearance(buildings, mode)
                graph = {tuple(n["world_pos"]): set() for n in roads["nodes"]}
                for segment in roads["segments"]:
                    a, b = map(tuple, segment["centerline"])
                    graph[a].add(b)
                    graph[b].add(a)
                todo, reached = [tuple(spawn)], set()
                while todo:
                    point = todo.pop()
                    if point not in reached:
                        reached.add(point)
                        todo.extend(graph[point] - reached)
                self.assertEqual(reached, set(graph))

    def test_single_district_props(self):
        for key, zone in (("house", "rural"), ("windmill", "urban")):
            with self.subTest(key=key):
                buildings, _, _ = self.draw(seed=42, building_count=3, topology="plaza_grid",
                                            style="plains", theme="single_style", quota={key: 3})
                self.assertEqual({b["district"] for b in buildings}, {zone})
                self.assertTrue(any(b["worldgen_tier"] == "prop" for b in buildings))

    def test_topologies(self):
        for seed in (17, 20261210):
            for topology in TOPOLOGIES:
                for count in (1, 8, 20, 35):
                    with self.subTest(seed=seed, topology=topology, count=count):
                        buildings, roads, _ = self.draw(seed=seed, topology=topology, building_count=count)
                        segments = {s["segment_id"]: s for s in roads["segments"]}
                        for a, b in combinations(buildings, 2):
                            gap = 2 if "prop" in (a["worldgen_tier"], b["worldgen_tier"]) else 4
                            self.assertFalse(overlaps(a["footprint_xz"], b["footprint_xz"], gap))
                        for b in buildings:
                            self.assertFalse(any(overlaps(b["footprint_xz"], s["bbox_xz"]) for s in segments.values()))
                            e = next(e for e in b["entrances"] if e["is_primary"])
                            junction, end = segments[e["connected_road_segment_id"]]["centerline"]
                            self.assertEqual(e["approach_world_pos"], end)
                            dx, dz = junction[0]-end[0], junction[2]-end[2]
                            facing = "east" if dx > 0 else "west" if dx < 0 else "south" if dz > 0 else "north"
                            self.assertEqual(facing, e["outdoor_facing"])

    def test_plaza_grid_perimeter_and_connectivity(self):
        for count in (1, 10, 11, 25, 26, 45, 46, 60):
            with self.subTest(count=count):
                buildings, roads, spawn = self.draw(seed=42, topology="plaza_grid", building_count=count)
                self.assertEqual(sum(b["worldgen_tier"] != "prop" for b in buildings), count)
                self.assertEqual(buildings[0]["subcategory"], "town_center")
                network = {tuple(n["world_pos"]): set() for n in roads["nodes"]}
                for s in roads["segments"]:
                    a, b = map(tuple, s["centerline"])
                    self.assertNotEqual(a, b)
                    self.assertNotIn(b, network[a])
                    network[a].add(b)
                    network[b].add(a)
                todo, seen = [tuple(spawn)], set()
                while todo:
                    pos = todo.pop()
                    if pos not in seen:
                        seen.add(pos)
                        todo.extend(network[pos] - seen)
                self.assertEqual(seen, set(network))
                r = max(x for x, _, _ in network)
                for b in buildings:
                    box = b["footprint_xz"]
                    self.assertTrue(min(box["min"]) > -r and max(box["max"]) < r)
                for axis in (0, 2):
                    for side in (-r, r):
                        on_side = sorted(p for p in network if p[axis] == side)
                        self.assertEqual(on_side[0][2-axis], -r)
                        self.assertEqual(on_side[-1][2-axis], r)
                        for a, b in zip(on_side, on_side[1:]):
                            self.assertIn(b, network[a])

    def test_plaza_grid_reproducible(self):
        self.assertEqual(self.draw(seed=42, building_count=60),
                         self.draw(seed=42, building_count=60, topology="plaza_grid"))
