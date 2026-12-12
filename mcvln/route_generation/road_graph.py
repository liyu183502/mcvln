"""根据道路拓扑和可通行地图构建特征锚点连接图。"""

from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import Any, Collection

from .anchors import Anchor, AnchorIssue, _in_bounds, _is_walkable


Point = tuple[int, int]


@dataclass(frozen=True)
class RoadEdge:
    """锚点之间经过物理验证的道路连接。"""

    from_anchor_id: str
    to_anchor_id: str
    road_segment_id: str
    distance: int
    path_grid: tuple[Point, ...]
    walkable: bool = True

    def path_from(self, anchor_id: str) -> tuple[Point, ...]:
        """返回从指定端点出发的有向路径。"""
        if anchor_id == self.from_anchor_id:
            return self.path_grid
        if anchor_id == self.to_anchor_id:
            return tuple(reversed(self.path_grid))
        raise ValueError(f"{anchor_id} is not an endpoint of this edge")

    def other(self, anchor_id: str) -> str:
        if anchor_id == self.from_anchor_id:
            return self.to_anchor_id
        if anchor_id == self.to_anchor_id:
            return self.from_anchor_id
        raise ValueError(f"{anchor_id} is not an endpoint of this edge")


@dataclass(frozen=True)
class RoadGraphIssue:
    """道路节点或道路连接的构建问题。"""

    item_id: str
    reason: str


@dataclass
class RoadGraph:
    """无向锚点连接图，允许不同道路段连接同一对锚点。"""

    anchors: dict[str, Anchor]
    edges: list[RoadEdge] = field(default_factory=list)
    issues: list[RoadGraphIssue] = field(default_factory=list)
    adjacency: dict[str, list[RoadEdge]] = field(default_factory=dict)
    skipped_entrances: list[AnchorIssue] = field(default_factory=list)

    def __post_init__(self):
        self.rebuild_adjacency()

    def rebuild_adjacency(self):
        """根据当前边集合重建邻接表。"""
        self.adjacency = {anchor_id: [] for anchor_id in self.anchors}

        for edge in self.edges:
            self.adjacency.setdefault(edge.from_anchor_id, []).append(edge)
            self.adjacency.setdefault(edge.to_anchor_id, []).append(edge)

    def neighbors(self, anchor_id: str) -> list[tuple[str, RoadEdge]]:
        """返回相邻锚点及对应道路边。"""
        if anchor_id not in self.anchors:
            raise KeyError(f"Unknown anchor: {anchor_id}")

        return [
            (edge.other(anchor_id), edge)
            for edge in self.adjacency.get(anchor_id, [])
        ]

    def get_edges(self, from_anchor_id: str, to_anchor_id: str) -> list[RoadEdge]:
        """获取两个锚点之间的全部道路连接。"""
        return [
            edge
            for edge in self.adjacency.get(from_anchor_id, [])
            if edge.other(from_anchor_id) == to_anchor_id
        ]


def build_road_graph(
    manifest: dict,
    anchors: list[Anchor],
    grid_map: Any,
    origin: tuple[int, int, int],
    feet_y: int,
    max_connector_distance: int = 3,
) -> RoadGraph:
    """构建经过物理验证的锚点图。

    道路段边：
        使用 centerline 和 width 生成道路走廊，在走廊内 BFS。

    建筑入口边：
        使用 entrance 的 connected_road_segment_id（或道路段的
        target_building_id）定位道路段，再从 approach 锚点连接到
        道路走廊，并分别连接到该道路段两端的道路节点。未指定道路的
        次入口也可以在相同距离限制内接入附近的主路。

    注意：未通过物理路径验证的连接不会加入图中，只写入 issues。
    """
    if len(origin) != 3:
        raise ValueError("origin must contain three coordinates")
    if type(max_connector_distance) is not int or max_connector_distance < 0:
        raise ValueError("max_connector_distance must be a non-negative integer")

    anchor_map = {anchor.anchor_id: anchor for anchor in anchors if anchor.valid}
    graph = RoadGraph(anchors=anchor_map)

    road_network = manifest.get("road_network", {})
    if not isinstance(road_network, dict):
        graph.issues.append(RoadGraphIssue("road_network", "road_network must be an object"))
        return graph

    node_to_anchor = {
        anchor.source_id: anchor
        for anchor in anchor_map.values()
        if anchor.source_kind == "road_node"
    }

    segment_records = _records(road_network.get("segments", []), ("segment_id", "id"))
    segment_info: dict[str, dict] = {}

    # 先构建道路段及道路节点之间的边。
    for mapping_id, segment in segment_records:
        segment_id_value = segment.get("segment_id", segment.get("id", mapping_id))
        if segment_id_value is None:
            graph.issues.append(RoadGraphIssue("road_segment", "missing segment_id"))
            continue

        segment_id = str(segment_id_value)
        from_node = _node_ref(segment.get("from_node"))
        to_node = _node_ref(segment.get("to_node"))

        if from_node is None or to_node is None:
            graph.issues.append(
                RoadGraphIssue(segment_id, "missing from_node or to_node")
            )
            continue

        start_anchor = node_to_anchor.get(from_node)
        end_anchor = node_to_anchor.get(to_node)
        if start_anchor is None or end_anchor is None:
            graph.issues.append(
                RoadGraphIssue(segment_id, "one or both endpoint anchors are invalid or missing")
            )
            continue

        centerline = _centerline_to_grid(
            segment.get("centerline"), origin, feet_y
        )
        if len(centerline) < 2:
            graph.issues.append(
                RoadGraphIssue(segment_id, "centerline must contain at least two valid points")
            )
            continue

        width = segment.get("width")
        if isinstance(width, bool) or not isinstance(width, (int, float)) or width <= 0:
            graph.issues.append(RoadGraphIssue(segment_id, "invalid road width"))
            continue

        if "bbox_xz" in segment:
            # 生成器给出含两端的世界坐标边界，偶数宽度的支路并非左右对称。
            x0, z0 = segment["bbox_xz"]["min"]
            x1, z1 = segment["bbox_xz"]["max"]
            ox, _, oz = origin
            corridor = {
                (x, z)
                for z in range(z0 - oz, z1 - oz + 1)
                for x in range(x0 - ox, x1 - ox + 1)
                if _in_bounds(grid_map, (x, z)) and _is_walkable(grid_map, (x, z))
            }
        else:
            corridor = _build_corridor(centerline, float(width), grid_map)

        start = start_anchor.grid_pos
        end = end_anchor.grid_pos
        if start is None or end is None:
            graph.issues.append(RoadGraphIssue(segment_id, "endpoint has no grid position"))
            continue

        # 节点锚点应位于道路走廊内；不通过任意空地连接补救。
        if start not in corridor or end not in corridor:
            graph.issues.append(
                RoadGraphIssue(segment_id, "road endpoint is outside its walkable corridor")
            )
            continue

        path = _bfs_path(start, end, grid_map, allowed=corridor)
        if path is None:
            graph.issues.append(
                RoadGraphIssue(segment_id, "no walkable path inside road corridor")
            )
            continue

        if len(path) < 2:
            graph.issues.append(
                RoadGraphIssue(segment_id, "road edge has zero movement distance")
            )
            continue

        edge = RoadEdge(
            from_anchor_id=start_anchor.anchor_id,
            to_anchor_id=end_anchor.anchor_id,
            road_segment_id=segment_id,
            distance=len(path) - 1,
            path_grid=tuple(path),
        )
        graph.edges.append(edge)

        segment_info[segment_id] = {
            "segment": segment,
            "corridor": corridor,
            "from_anchor": start_anchor,
            "to_anchor": end_anchor,
        }

    # 只在已通过走廊验证的路段上找连接点，不借用其他建筑的专属支路。
    by_building: dict[str, list[str]] = {}
    public_roads: dict[Point, str] = {}
    for segment_id in sorted(segment_info):
        info = segment_info[segment_id]
        owner = info["segment"].get("target_building_id")
        if owner is not None:
            by_building.setdefault(str(owner), []).append(segment_id)
        elif info["segment"].get("kind", "main") == "main":
            for point in info["corridor"]:
                public_roads.setdefault(point, segment_id)

    footprints = _building_footprints(manifest, origin)
    occupied = {a.grid_pos for a in anchor_map.values() if a.grid_pos is not None}
    building_anchors = [a for a in anchor_map.values() if a.source_kind == "building"]
    for anchor in building_anchors:
        start = anchor.grid_pos
        if start is None:
            continue

        optional = anchor.metadata.get("optional_entrance", False)
        connected_segment_ids = by_building.get(anchor.source_id, [])
        if anchor.connected_road_segment_id:
            connected_segment_ids = [anchor.connected_road_segment_id]

        inferred = None
        if optional:
            # 建筑关联的是主入口支路，侧门可能面向另一条街。依次尝试
            # 本建筑道路与公共主路，均须通过有限距离的可通行网格搜索。
            own_roads = {p: sid for sid in connected_segment_ids if sid in segment_info
                         for p in segment_info[sid]["corridor"]}
            connected_segment_ids = []
            for roads in (own_roads, public_roads):
                if roads:
                    inferred = _bfs_to_set(start, roads, grid_map, max_connector_distance,
                                           footprints, occupied)
                    if inferred:
                        connected_segment_ids = [roads[inferred[-1]]]
                        break
        elif not connected_segment_ids:
            graph.issues.append(
                RoadGraphIssue(anchor.anchor_id, "no connected road segment is specified")
            )
            continue

        attached = False
        for segment_id in connected_segment_ids:
            info = segment_info.get(segment_id)
            if info is None:
                graph.issues.append(
                    RoadGraphIssue(
                        anchor.anchor_id,
                        f"connected road segment {segment_id} is missing or invalid",
                    )
                )
                continue

            corridor = info["corridor"]
            connector = inferred or _bfs_to_set(
                start,
                corridor,
                grid_map,
                max_distance=max_connector_distance,
            )
            if connector is None:
                graph.issues.append(
                    RoadGraphIssue(
                        anchor.anchor_id,
                        f"cannot connect to road segment {segment_id} "
                        f"within {max_connector_distance} blocks",
                    )
                )
                continue

            road_cell = connector[-1]
            for endpoint in (info["from_anchor"], info["to_anchor"]):
                endpoint_pos = endpoint.grid_pos
                if endpoint_pos is None:
                    continue

                road_path = _bfs_path(
                    road_cell,
                    endpoint_pos,
                    grid_map,
                    allowed=corridor,
                )
                if road_path is None:
                    if optional:
                        continue
                    graph.issues.append(
                        RoadGraphIssue(
                            anchor.anchor_id,
                            f"no corridor path to endpoint {endpoint.anchor_id} "
                            f"on segment {segment_id}",
                        )
                    )
                    continue

                full_path = connector + road_path[1:]
                if len(full_path) < 2:
                    continue
                if optional and not occupied.isdisjoint(full_path[1:-1]):
                    continue

                graph.edges.append(
                    RoadEdge(
                        from_anchor_id=anchor.anchor_id,
                        to_anchor_id=endpoint.anchor_id,
                        road_segment_id=segment_id,
                        distance=len(full_path) - 1,
                        path_grid=tuple(full_path),
                    )
                )
                attached = True

        if not attached and optional:
            del graph.anchors[anchor.anchor_id]
            graph.skipped_entrances.append(AnchorIssue(
                anchor.anchor_id, f"no reachable road within {max_connector_distance} blocks"
            ))
        elif not attached:
            graph.issues.append(
                RoadGraphIssue(anchor.anchor_id, "building approach could not be attached")
            )

    graph.rebuild_adjacency()
    return graph


def _building_footprints(manifest: dict, origin: tuple[int, int, int]) -> list[tuple[int, int, int, int]]:
    """保留闭区间边界，避免从侧门穿过可站立的建筑内部抄近路。"""
    ox, _, oz = origin
    boxes = []
    for _, building in _records(manifest.get("buildings")):
        box = building.get("footprint_xz") or building.get("bbox")
        if isinstance(box, dict):
            lo, hi = _coordinate(box.get("min"), 0), _coordinate(box.get("max"), 0)
            if lo and hi:
                boxes.append((lo[0] - ox, lo[1] - oz, hi[0] - ox, hi[1] - oz))
    return boxes


def _records(value: Any, id_keys: tuple[str, ...] = ()) -> list[tuple[str | None, dict]]:
    result = []

    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                result.append((None, item))
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict):
                record_id = str(key)
                for id_key in id_keys:
                    if item.get(id_key) is not None:
                        record_id = str(item[id_key])
                        break
                result.append((record_id, item))

    return result


def _node_ref(value: Any) -> str | None:
    if isinstance(value, (str, int)):
        return str(value)
    if isinstance(value, dict):
        for key in ("node_id", "id"):
            if value.get(key) is not None:
                return str(value[key])
    return None


def _coordinate(value: Any, feet_y: int) -> Point | None:
    if isinstance(value, dict):
        if "x" not in value or "z" not in value:
            return None
        x, z = value["x"], value["z"]
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        x, z = value
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        x, _, z = value
    else:
        return None

    if (
        isinstance(x, bool) or isinstance(z, bool)
        or not isinstance(x, (int, float))
        or not isinstance(z, (int, float))
        or int(x) != x or int(z) != z
    ):
        return None

    return int(x), int(z)


def _centerline_to_grid(
    centerline: Any,
    origin: tuple[int, int, int],
    feet_y: int,
) -> list[Point]:
    if not isinstance(centerline, list):
        return []

    ox, _, oz = origin
    points = []

    for value in centerline:
        point = _coordinate(value, feet_y)
        if point is None:
            return []
        wx, wz = point
        grid_point = (wx - ox, wz - oz)
        if not points or points[-1] != grid_point:
            points.append(grid_point)

    return points


def _point_segment_distance(
    point: Point,
    start: Point,
    end: Point,
) -> float:
    px, pz = point
    ax, az = start
    bx, bz = end

    dx = bx - ax
    dz = bz - az
    length_sq = dx * dx + dz * dz

    if length_sq == 0:
        return hypot(px - ax, pz - az)

    t = ((px - ax) * dx + (pz - az) * dz) / length_sq
    t = max(0.0, min(1.0, t))
    closest_x = ax + t * dx
    closest_z = az + t * dz
    return hypot(px - closest_x, pz - closest_z)


def _build_corridor(
    centerline: list[Point],
    width: float,
    grid_map: Any,
) -> set[Point]:
    """将道路中心线和宽度栅格化为可通行道路区域。"""
    radius = width / 2.0 + 0.25
    corridor: set[Point] = set()

    segments = list(zip(centerline, centerline[1:]))
    for start, end in segments:
        min_x = int(min(start[0], end[0]) - radius - 1)
        max_x = int(max(start[0], end[0]) + radius + 1)
        min_z = int(min(start[1], end[1]) - radius - 1)
        max_z = int(max(start[1], end[1]) + radius + 1)

        for z in range(min_z, max_z + 1):
            for x in range(min_x, max_x + 1):
                point = (x, z)
                if not _in_bounds(grid_map, point):
                    continue
                if not _is_walkable(grid_map, point):
                    continue
                if _point_segment_distance(point, start, end) <= radius:
                    corridor.add(point)

    for point in centerline:
        if _in_bounds(grid_map, point) and _is_walkable(grid_map, point):
            corridor.add(point)

    return corridor


def _walkable_neighbors(grid_map: Any, point: Point):
    x, z = point
    for nxt in ((x + 1, z), (x, z + 1), (x - 1, z), (x, z - 1)):
        if _in_bounds(grid_map, nxt) and _is_walkable(grid_map, nxt):
            yield nxt


def _bfs_path(
    start: Point,
    goal: Point,
    grid_map: Any,
    allowed: set[Point] | None = None,
) -> list[Point] | None:
    if start == goal:
        return [start]

    if not _is_walkable(grid_map, start) or not _is_walkable(grid_map, goal):
        return None

    if allowed is not None and (start not in allowed or goal not in allowed):
        return None

    queue = deque([start])
    parent: dict[Point, Point | None] = {start: None}

    while queue:
        current = queue.popleft()
        for nxt in _walkable_neighbors(grid_map, current):
            if nxt in parent:
                continue
            if allowed is not None and nxt not in allowed:
                continue

            parent[nxt] = current
            if nxt == goal:
                return _restore_path(parent, goal)
            queue.append(nxt)

    return None


def _bfs_to_set(
    start: Point,
    targets: Collection[Point],
    grid_map: Any,
    max_distance: int,
    footprints: Collection[tuple[int, int, int, int]] = (),
    occupied: Collection[Point] = (),
) -> list[Point] | None:
    """在全体可通行格中寻找入口到道路走廊的有限长度连接。"""
    def inside_building(point: Point) -> bool:
        x, z = point
        return any(x0 <= x <= x1 and z0 <= z <= z1 for x0, z0, x1, z1 in footprints)

    if inside_building(start):
        return None
    if start in targets:
        return [start]
    if not _is_walkable(grid_map, start):
        return None

    queue = deque([start])
    parent: dict[Point, Point | None] = {start: None}
    distance = {start: 0}

    while queue:
        current = queue.popleft()
        if distance[current] >= max_distance:
            continue

        for nxt in _walkable_neighbors(grid_map, current):
            if nxt in parent or inside_building(nxt):
                continue

            parent[nxt] = current
            distance[nxt] = distance[current] + 1

            if nxt in targets:
                return _restore_path(parent, nxt)

            # 长路线不允许边的中间格跨过其他锚点。
            if nxt not in occupied:
                queue.append(nxt)

    return None


def _restore_path(
    parent: dict[Point, Point | None],
    goal: Point,
) -> list[Point]:
    path = []
    current: Point | None = goal

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()
    return path
