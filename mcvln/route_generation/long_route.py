"""在特征锚点图上生成并验收完整长距离路线。"""

from collections import Counter, deque
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

from .anchors import Anchor, extract_and_validate_anchors
from .config import RouteConfig
from .road_graph import RoadEdge, RoadGraph, build_road_graph


Point = tuple[int, int]


@dataclass
class RouteGenerationResult:
    """批量路线生成结果。"""

    routes: list[dict]
    report: dict
    routes_path: Path
    report_path: Path


class _GridMap:
    """二维可通行地图的轻量查询接口。"""

    def __init__(self, grid: np.ndarray):
        self.grid = grid
        self.length, self.width = grid.shape

    def in_bounds(self, point: Point) -> bool:
        x, z = point
        return 0 <= x < self.width and 0 <= z < self.length

    def is_walkable(self, point: Point) -> bool:
        x, z = point
        return self.in_bounds(point) and bool(self.grid[z, x] == 1)


def _load_inputs(config: RouteConfig) -> tuple[_GridMap, dict]:
    """读取并检查可通行地图和世界语义清单。"""
    if not config.map_path.is_file():
        raise FileNotFoundError(f"Walkable map not found: {config.map_path}")

    if not config.manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {config.manifest_path}")

    with config.manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must contain a JSON object")

    if config.map_path.suffix == ".json":
        data = json.loads(config.map_path.read_text(encoding="utf-8"))
        world = manifest["world"]
        x, _, z = world["bounds"]["min"]
        width, _, length = world["bounds"]["size"]
        origin = [x, world["feet_y"], z]
        if (data["world_id"] != config.world_id or data["origin"] != origin
                or list(config.origin) != origin or config.feet_y != origin[1]):
            raise ValueError("walkable map world ID, origin or feet height mismatch")
        grid = np.asarray(data["grid"])
        if (grid.shape != (length, width)
                or (data["length"], data["width"]) != (length, width)):
            raise ValueError("walkable map dimensions disagree with the manifest")
    else:
        grid = np.load(config.map_path, allow_pickle=False)
    if grid.ndim != 2 or 0 in grid.shape:
        raise ValueError("walkable map must be a non-empty 2D array")
    if grid.dtype.kind not in "buif" or not np.all((grid == 0) | (grid == 1)):
        raise ValueError("walkable map must contain only 0 and 1")

    return _GridMap(grid.astype(np.uint8, copy=False)), manifest


def _edge_path(
    edge: RoadEdge,
    from_anchor_id: str,
    graph: RoadGraph,
) -> tuple[Point, ...] | None:
    """获取边的有向网格路径，并验证端点、距离和局部连续性。"""
    try:
        path = edge.path_from(from_anchor_id)
    except (AttributeError, ValueError):
        return None

    if len(path) < 2:
        return None

    start_anchor = graph.anchors.get(from_anchor_id)
    to_anchor = graph.anchors.get(edge.other(from_anchor_id))

    if start_anchor is None or to_anchor is None:
        return None

    if start_anchor.grid_pos is None or to_anchor.grid_pos is None:
        return None

    if path[0] != start_anchor.grid_pos or path[-1] != to_anchor.grid_pos:
        return None

    if edge.distance != len(path) - 1:
        return None

    if len(set(path)) != len(path):
        return None

    # 边的内部路径不能穿过其他锚点，否则锚点图会漏记实际经过的特征点。
    endpoint_ids = {from_anchor_id, edge.other(from_anchor_id)}
    interior = set(path[1:-1])
    for anchor_id, anchor in graph.anchors.items():
        if anchor_id not in endpoint_ids and anchor.grid_pos in interior:
            return None

    for a, b in zip(path, path[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return None

    return path


def _edge_available(
    edge: RoadEdge,
    from_anchor_id: str,
    graph: RoadGraph,
    grid_map: _GridMap,
    used_grid: set[Point],
    no_revisit_grid: bool,
) -> tuple[Point, ...] | None:
    if not edge.walkable or edge.distance < 1:
        return None

    path = _edge_path(edge, from_anchor_id, graph)
    if path is None:
        return None

    if any(not grid_map.is_walkable(point) for point in path):
        return None

    if no_revisit_grid and any(point in used_grid for point in path[1:]):
        return None

    return path


def _allowed_nodes(
    graph: RoadGraph,
    used_anchors: set[str],
    used_grid: set[Point],
    no_revisit_anchors: bool,
    no_revisit_grid: bool,
) -> set[str]:
    allowed = set(graph.anchors)

    if no_revisit_anchors:
        allowed.difference_update(used_anchors)

    if no_revisit_grid:
        for anchor_id, anchor in graph.anchors.items():
            if anchor.grid_pos in used_grid:
                allowed.discard(anchor_id)

    return allowed


def _remaining_distances_with_grid(
    graph: RoadGraph,
    goal: str,
    allowed_nodes: set[str],
    grid_map: _GridMap,
    used_grid: set[Point],
    no_revisit_grid: bool,
) -> tuple[dict[str, int], dict[str, int]]:
    """带物理地图检查的反向 Dijkstra 和 BFS。"""
    if goal not in allowed_nodes:
        return {}, {}

    distance = {goal: 0}
    heap = [(0, goal)]

    while heap:
        dist, current = heapq.heappop(heap)
        if dist != distance.get(current):
            continue

        for neighbor, edge in graph.neighbors(current):
            if neighbor not in allowed_nodes:
                continue

            path = _edge_available(
                edge,
                neighbor,
                graph,
                grid_map,
                used_grid,
                no_revisit_grid,
            )
            if path is None:
                continue

            new_dist = dist + edge.distance
            if new_dist < distance.get(neighbor, float("inf")):
                distance[neighbor] = new_dist
                heapq.heappush(heap, (new_dist, neighbor))

    hops = {goal: 0}
    queue = deque([goal])

    while queue:
        current = queue.popleft()
        for neighbor, edge in graph.neighbors(current):
            if neighbor not in allowed_nodes or neighbor in hops:
                continue

            path = _edge_available(
                edge,
                neighbor,
                graph,
                grid_map,
                used_grid,
                no_revisit_grid,
            )
            if path is None:
                continue

            hops[neighbor] = hops[current] + 1
            queue.append(neighbor)

    return distance, hops


def _search_anchor_path(
    graph: RoadGraph,
    grid_map: _GridMap,
    start: str,
    goal: str,
    config: RouteConfig,
    rng: random.Random,
    max_states: int,
) -> tuple[list[str], list[RoadEdge], list[tuple[Point, ...]]] | None:
    """通过随机 DFS + 反向最短距离剪枝寻找满足预算的锚点路径。"""
    start_anchor = graph.anchors[start]
    goal_anchor = graph.anchors[goal]

    if start_anchor.grid_pos is None or goal_anchor.grid_pos is None:
        return None

    path_ids = [start]
    path_edges: list[RoadEdge] = []
    edge_paths: list[tuple[Point, ...]] = []

    used_anchors = {start}
    used_grid = {start_anchor.grid_pos}
    state_count = 0

    def dfs(current: str, used_steps: int):
        nonlocal state_count
        state_count += 1

        if state_count > max_states:
            return None

        if current == goal:
            if (
                config.min_steps <= used_steps <= config.max_steps
                and config.min_anchors <= len(path_ids) <= config.max_anchors
            ):
                return list(path_ids), list(path_edges), list(edge_paths)
            return None

        if len(path_ids) >= config.max_anchors:
            return None

        allowed_nodes = _allowed_nodes(
            graph,
            used_anchors,
            used_grid,
            config.no_revisit_anchors,
            config.no_revisit_grid,
        )

        distances, hops = _remaining_distances_with_grid(
            graph,
            goal,
            allowed_nodes,
            grid_map,
            used_grid,
            config.no_revisit_grid,
        )

        options = []
        for next_id, edge in graph.neighbors(current):
            if config.no_revisit_anchors and next_id in used_anchors:
                continue
            if next_id not in allowed_nodes:
                continue

            next_anchor = graph.anchors[next_id]
            if next_anchor.grid_pos is None:
                continue
            if config.no_revisit_grid and next_anchor.grid_pos in used_grid:
                continue

            segment_path = _edge_available(
                edge,
                current,
                graph,
                grid_map,
                used_grid,
                config.no_revisit_grid,
            )
            if segment_path is None:
                continue

            segment_steps = len(segment_path) - 1
            new_steps = used_steps + segment_steps

            if new_steps > config.max_steps:
                continue

            remaining = distances.get(next_id)
            remaining_hops = hops.get(next_id)
            if remaining is None or remaining_hops is None:
                continue

            if new_steps + remaining > config.max_steps:
                continue

            min_final_anchors = len(path_ids) + remaining_hops + 1
            if min_final_anchors > config.max_anchors:
                continue

            options.append((next_id, edge, segment_path))

        rng.shuffle(options)

        for next_id, edge, segment_path in options:
            added_grid = list(segment_path[1:])

            path_ids.append(next_id)
            path_edges.append(edge)
            edge_paths.append(segment_path)
            used_anchors.add(next_id)
            used_grid.update(added_grid)

            result = dfs(next_id, used_steps + len(segment_path) - 1)
            if result is not None:
                return result

            path_ids.pop()
            path_edges.pop()
            edge_paths.pop()

            if config.no_revisit_anchors:
                used_anchors.remove(next_id)

            if config.no_revisit_grid:
                for point in added_grid:
                    used_grid.remove(point)
            else:
                # used_grid is irrelevant when revisits are allowed.
                pass

            if state_count > max_states:
                break

        return None

    return dfs(start, 0)


def _expand_path(
    anchor_ids: list[str],
    edge_paths: list[tuple[Point, ...]],
) -> list[Point] | None:
    if not anchor_ids or len(anchor_ids) != len(edge_paths) + 1:
        return None

    path = []
    for i, segment in enumerate(edge_paths):
        if not segment:
            return None

        if segment[0] == segment[-1]:
            return None

        if i == 0:
            path.extend(segment)
        else:
            if path[-1] != segment[0]:
                return None
            path.extend(segment[1:])

    return path


def _validate_route(
    anchor_ids: list[str],
    path_grid: list[Point],
    graph: RoadGraph,
    grid_map: _GridMap,
    config: RouteConfig,
) -> str | None:
    if len(anchor_ids) < config.min_anchors or len(anchor_ids) > config.max_anchors:
        return "anchor_count_out_of_range"

    if len(path_grid) < 2:
        return "path_too_short"

    num_steps = len(path_grid) - 1
    if not config.min_steps <= num_steps <= config.max_steps:
        return "step_count_out_of_range"

    if config.no_revisit_anchors and len(anchor_ids) != len(set(anchor_ids)):
        return "repeated_anchor"

    if config.no_revisit_grid and len(path_grid) != len(set(path_grid)):
        return "repeated_grid_position"

    for point in path_grid:
        if not grid_map.in_bounds(point):
            return "grid_position_out_of_bounds"
        if not grid_map.is_walkable(point):
            return "grid_position_not_walkable"

    for a, b in zip(path_grid, path_grid[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return "non_adjacent_grid_move"

    for anchor_id in anchor_ids:
        anchor = graph.anchors.get(anchor_id)
        if anchor is None or anchor.grid_pos is None:
            return "missing_anchor_position"

    # 检查锚点是否按序出现在完整轨迹中。
    cursor = 0
    for anchor_id in anchor_ids:
        target = graph.anchors[anchor_id].grid_pos
        while cursor < len(path_grid) and path_grid[cursor] != target:
            cursor += 1
        if cursor == len(path_grid):
            return "anchor_order_mismatch"
        cursor += 1

    return None


def _make_route_record(
    route_id: str,
    route_seed: int,
    anchor_ids: list[str],
    edges: list[RoadEdge],
    edge_paths: list[tuple[Point, ...]],
    graph: RoadGraph,
    grid_map: _GridMap,
    config: RouteConfig,
) -> tuple[dict | None, str | None]:
    path_grid = _expand_path(anchor_ids, edge_paths)
    if path_grid is None:
        return None, "path_expansion_failed"

    reason = _validate_route(anchor_ids, path_grid, graph, grid_map, config)
    if reason is not None:
        return None, reason

    ox, _, oz = config.origin
    path_world = [[x + ox, config.feet_y, z + oz] for x, z in path_grid]

    anchor_records = []
    for anchor_id in anchor_ids:
        anchor = graph.anchors[anchor_id]
        anchor_records.append({
            "anchor_id": anchor.anchor_id,
            "anchor_type": anchor.anchor_type,
            "source_id": anchor.source_id,
            "source_kind": anchor.source_kind,
            "world_pos": list(anchor.world_pos),
            "grid_pos": list(anchor.grid_pos),
        })

    route = {
        "route_id": route_id,
        "world_id": config.world_id,
        "seed": route_seed,
        "start_anchor_id": anchor_ids[0],
        "goal_anchor_id": anchor_ids[-1],
        "anchor_ids": anchor_ids,
        "anchors": anchor_records,
        "road_segment_ids": [edge.road_segment_id for edge in edges],
        "edge_distances": [edge.distance for edge in edges],
        "path_grid": [list(point) for point in path_grid],
        "path_world": path_world,
        "num_steps": len(path_grid) - 1,
    }

    return route, None


def _generate_one_route(
    graph: RoadGraph,
    grid_map: _GridMap,
    config: RouteConfig,
    rng: random.Random,
    route_index: int,
    seen_routes: set[tuple],
) -> tuple[dict | None, Counter]:
    """随机采样起终点并搜索一条满足约束的完整路线。"""
    failures = Counter()
    anchor_ids = sorted(graph.anchors)

    if len(anchor_ids) < config.min_anchors:
        failures["not_enough_valid_anchors"] += 1
        return None, failures

    if not graph.edges:
        failures["empty_road_graph"] += 1
        return None, failures

    max_states = getattr(config, "max_search_states", 10000)

    for attempt in range(config.max_sampling_attempts):
        start, goal = rng.sample(anchor_ids, 2)
        route_seed = rng.randrange(0, 2**32)
        route_rng = random.Random(route_seed)

        search_result = _search_anchor_path(
            graph,
            grid_map,
            start,
            goal,
            config,
            route_rng,
            max_states,
        )

        if search_result is None:
            failures["no_feasible_anchor_path"] += 1
            continue

        route_anchor_ids, edges, edge_paths = search_result
        route, reason = _make_route_record(
            route_id=f"route_{route_index:06d}",
            route_seed=route_seed,
            anchor_ids=route_anchor_ids,
            edges=edges,
            edge_paths=edge_paths,
            graph=graph,
            grid_map=grid_map,
            config=config,
        )

        if reason is not None:
            failures[reason] += 1
            continue

        key = (
            tuple(route["anchor_ids"]),
            tuple(tuple(point) for point in route["path_grid"]),
        )
        if key in seen_routes:
            failures["duplicate_route"] += 1
            continue

        seen_routes.add(key)
        return route, failures

    if not failures:
        failures["sampling_failed"] += 1

    return None, failures


def generate_routes(config: RouteConfig) -> RouteGenerationResult:
    """读取地图和 manifest，构建锚点图并批量生成长路线。

    输出：
        output_dir/routes.json
        output_dir/generation_report.json
    """
    if not isinstance(config, RouteConfig):
        raise TypeError("config must be a RouteConfig")

    grid_map, manifest = _load_inputs(config)

    anchor_result = extract_and_validate_anchors(
        manifest=manifest,
        grid_map=grid_map,
        origin=config.origin,
        feet_y=config.feet_y,
    )

    graph = build_road_graph(
        manifest=manifest,
        anchors=anchor_result.anchors,
        grid_map=grid_map,
        origin=config.origin,
        feet_y=config.feet_y,
        max_connector_distance=getattr(config, "max_connector_distance", 3),
    )

    rng = random.Random(config.seed)
    routes = []
    seen_routes: set[tuple] = set()
    failure_counts = Counter()

    for route_index in range(1, config.num_routes + 1):
        route, failures = _generate_one_route(
            graph=graph,
            grid_map=grid_map,
            config=config,
            rng=rng,
            route_index=route_index,
            seen_routes=seen_routes,
        )
        failure_counts.update(failures)

        if route is not None:
            routes.append(route)

    road_network = manifest.get("road_network", {})
    manifest_segments = road_network.get("segments", []) if isinstance(road_network, dict) else []
    if isinstance(manifest_segments, dict):
        road_segments_in_manifest = len(manifest_segments)
    elif isinstance(manifest_segments, list):
        road_segments_in_manifest = len(manifest_segments)
    else:
        road_segments_in_manifest = 0

    skipped = anchor_result.skipped_entrances + graph.skipped_entrances
    report = {
        "world_id": config.world_id,
        "seed": config.seed,
        "total_anchors": len(graph.anchors) + len(anchor_result.issues) + len(skipped),
        "valid_anchors": len(graph.anchors),
        "skipped_entrances": [
            {"anchor_id": item.anchor_id, "reason": item.reason} for item in skipped
        ],
        "anchor_issues": [
            {"anchor_id": issue.anchor_id, "reason": issue.reason}
            for issue in anchor_result.issues
        ],
        "road_segments_in_manifest": road_segments_in_manifest,
        "valid_graph_edges": len(graph.edges),
        "graph_issues_count": len(graph.issues),
        "road_graph_issues": [
            {"item_id": issue.item_id, "reason": issue.reason}
            for issue in graph.issues
        ],
        "requested_routes": config.num_routes,
        "generated_routes": len(routes),
        "failed_routes": config.num_routes - len(routes),
        "validation_passed": len(routes),
        "failure_reasons": dict(failure_counts),
    }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    routes_path = config.output_dir / "routes.json"
    report_path = config.output_dir / "generation_report.json"

    routes_data = {
        "world_id": config.world_id,
        "seed": config.seed,
        "routes": routes,
    }

    with routes_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(routes_data, f, ensure_ascii=False, indent=2)
        f.write("\n")

    with report_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return RouteGenerationResult(
        routes=routes,
        report=report,
        routes_path=routes_path,
        report_path=report_path,
    )
