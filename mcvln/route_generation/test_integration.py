import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import RouteConfig, build_road_graph, extract_and_validate_anchors, generate_routes
from .long_route import _GridMap


class MapIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.map_data = dict(world_id=self.directory.name, origin=[-4, 13, -8],
                             width=5, length=3, grid=[[1] * 5 for _ in range(3)])
        self.map_path = self.directory / "walkable_map.json"
        self.map_path.write_text(json.dumps(self.map_data))
        nodes = [dict(node_id=str(i), world_pos=[-4 + i * 2, 13, -7]) for i in range(3)]
        segments = []
        for i in range(2):
            a, b = nodes[i]["world_pos"], nodes[i + 1]["world_pos"]
            segments.append(dict(segment_id=str(i), from_node=str(i), to_node=str(i + 1),
                                 width=2, centerline=[a, b],
                                 bbox_xz={"min": [a[0], -7], "max": [b[0], -6]}))
        manifest = dict(world=dict(feet_y=13, bounds=dict(min=[-4, 0, -8], size=[5, 32, 3])),
                        road_network=dict(nodes=nodes, segments=segments))
        (self.directory / "manifest.json").write_text(json.dumps(manifest))
        self.config = RouteConfig.from_map_dir(self.directory, num_routes=1, min_steps=4, seed=42)

    def test_json_outputs_and_legacy_npy(self):
        result = generate_routes(self.config)
        routes = json.loads(result.routes_path.read_bytes())["routes"]
        self.assertEqual(json.loads(result.report_path.read_bytes())["generated_routes"], 1)
        self.assertEqual(routes[0]["num_steps"], 4)
        self.assertEqual(routes[0]["path_world"], [[x - 4, 13, z - 8] for x, z in routes[0]["path_grid"]])
        self.config.map_path = self.directory / "walkable_map.npy"
        np.save(self.config.map_path, self.map_data["grid"])
        self.assertEqual(generate_routes(self.config).routes, routes)

    def test_mismatched_metadata(self):
        for key, value in (("origin", [0, 13, 0]), ("world_id", "other"), ("width", 4)):
            with self.subTest(key=key):
                self.map_path.write_text(json.dumps({**self.map_data, key: value}))
                with self.assertRaises(ValueError):
                    generate_routes(self.config)

    def test_path_cannot_detour_outside_segment_bounds(self):
        self.map_data["grid"][1][1] = self.map_data["grid"][2][1] = 0
        self.map_path.write_text(json.dumps(self.map_data))
        self.assertEqual(generate_routes(self.config).routes, [])

    def test_secondary_entrances_are_optional_but_declared_connections_are_checked(self):
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["buildings"] = [dict(instance_id="hall", primary_entrance_id="front", entrances=[
            dict(id="front", approach_world_pos=[-4, 13, -7], connected_road_segment_id="0"),
            dict(id="upstairs", role="upper_level"),
            dict(id="inner", role="interior", approach_world_pos=[-1, 13, -8]),
            dict(id="unknown", is_primary=False, role="unknown"),
            dict(id="far", role="street_connection", approach_world_pos=[0, 13, -8]),
        ])]
        path.write_text(json.dumps(manifest))
        self.config.max_connector_distance = 0
        result = generate_routes(self.config)
        self.assertEqual(len(result.routes), 1)
        self.assertEqual(result.report["anchor_issues"], [])
        self.assertEqual(result.report["road_graph_issues"], [])
        self.assertEqual(result.report["valid_anchors"], 4)
        self.assertEqual({row["anchor_id"].split(":")[-1] for row in result.report["skipped_entrances"]},
                         {"upstairs", "inner", "unknown", "far"})

        entries = manifest["buildings"][0]["entrances"]
        del entries[0]["approach_world_pos"]
        entries[-1]["connected_road_segment_id"] = "missing"
        manifest["buildings"].append(dict(instance_id="legacy", entrances=[dict(id="door")]))
        path.write_text(json.dumps(manifest))
        report = generate_routes(self.config).report
        self.assertEqual({i["anchor_id"] for i in report["anchor_issues"]},
                         {"building:hall:entrance:front", "building:legacy:entrance:door"})
        self.assertTrue(any("missing" in i["reason"] for i in report["road_graph_issues"]))

    def test_side_door_reaches_public_road_without_crossing_buildings(self):
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        manifest["road_network"]["segments"][0]["target_building_id"] = "hall"
        manifest["buildings"] = [dict(instance_id="hall", entrances=[
            dict(id="front", is_primary=True, approach_world_pos=[-4, 13, -7]),
            dict(id="side", is_primary=False, role="street_connection", approach_world_pos=[0, 13, -9]),
        ])]
        grid = _GridMap(np.ones((4, 5), dtype=np.uint8))
        origin = (-4, 13, -9)
        anchors = extract_and_validate_anchors(manifest, grid, origin, 13).anchors
        side = "building:hall:entrance:side"
        graph = build_road_graph(manifest, anchors, grid, origin, 13, max_connector_distance=2)
        self.assertEqual({edge.road_segment_id for edge in graph.adjacency[side]}, {"1"})
        manifest["buildings"][0]["footprint_xz"] = dict(min=[-2, -8], max=[0, -8])
        graph = build_road_graph(manifest, anchors, grid, origin, 13, max_connector_distance=2)
        self.assertNotIn(side, graph.anchors)
        self.assertEqual([item.anchor_id for item in graph.skipped_entrances], [side])
        self.assertEqual(graph.issues, [])
