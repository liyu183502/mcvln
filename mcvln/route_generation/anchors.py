"""从 manifest.json 提取并验证路线导航锚点。"""

from dataclasses import dataclass, field
from typing import Any


Point = tuple[int, int]
WorldPoint = tuple[int, int, int]


@dataclass(frozen=True)
class Anchor:
    """经过候选提取的导航锚点。

    grid_pos 在通过地图验证前为 None。
    """

    anchor_id: str
    anchor_type: str
    world_pos: WorldPoint
    source_id: str
    source_kind: str
    connected_road_segment_id: str | None = None
    grid_pos: Point | None = None
    valid: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class AnchorIssue:
    """锚点提取或验证过程中的问题。"""

    anchor_id: str
    reason: str


@dataclass
class AnchorResult:
    """锚点处理结果。"""

    anchors: list[Anchor]
    issues: list[AnchorIssue]
    skipped_entrances: list[AnchorIssue] = field(default_factory=list)


def _records(value: Any, id_keys: tuple[str, ...] = ()) -> list[tuple[str | None, dict]]:
    """兼容列表形式和以 ID 为键的字典形式。"""
    result = []

    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                result.append((None, item))
        return result

    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict):
                record_id = str(key)
                for id_key in id_keys:
                    if item.get(id_key) is not None:
                        record_id = str(item[id_key])
                        break
                result.append((record_id, item))

    return result


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if int(value) != value:
        return None
    return int(value)


def _world_position(value: Any, feet_y: int) -> WorldPoint | None:
    """解析世界坐标；允许二维 [x, z]，并使用固定导航高度补齐 y。"""
    if isinstance(value, dict):
        if "x" not in value or "z" not in value:
            return None
        x = _integer(value["x"])
        z = _integer(value["z"])
        y = _integer(value.get("y", feet_y))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        x = _integer(value[0])
        z = _integer(value[1])
        y = feet_y
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        x = _integer(value[0])
        y = _integer(value[1])
        z = _integer(value[2])
    else:
        return None

    if x is None or y is None or z is None:
        return None

    return x, y, z


def _road_navigation_position(value: Any, feet_y: int) -> WorldPoint | None:
    """将道路节点位置映射到玩家脚部高度。

    道路拓扑坐标可能记录道路方块所在高度（feet_y - 1），
    也可能直接记录玩家导航高度（feet_y）。二维坐标默认使用 feet_y。
    """
    if isinstance(value, dict):
        if "x" not in value or "z" not in value:
            return None
        x_value, z_value = value["x"], value["z"]
        y_value = value.get("y", feet_y)
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        x_value, z_value = value
        y_value = feet_y
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        x_value, y_value, z_value = value
    else:
        return None

    x = _integer(x_value)
    y = _integer(y_value)
    z = _integer(z_value)

    if x is None or y is None or z is None:
        return None
    if y not in (feet_y, feet_y - 1):
        return None

    return x, feet_y, z


def _node_position(node: dict, feet_y: int) -> WorldPoint | None:
    for key in ("world_pos", "position", "pos", "coordinates"):
        if key in node:
            position = _road_navigation_position(node[key], feet_y)
            if position is not None:
                return position

    if "x" in node and "z" in node:
        return _road_navigation_position(node, feet_y)

    return None


def _segment_node_id(value: Any) -> str | None:
    if isinstance(value, (str, int)):
        return str(value)

    if isinstance(value, dict):
        for key in ("node_id", "id"):
            if value.get(key) is not None:
                return str(value[key])

    return None


def _centerline_endpoint(segment: dict, endpoint: str, feet_y: int) -> WorldPoint | None:
    centerline = segment.get("centerline")
    if not isinstance(centerline, list) or not centerline:
        return None

    point = centerline[0] if endpoint == "from" else centerline[-1]
    # 中心线描述道路方块位置；路线锚点统一位于玩家脚部高度。
    parsed = _coordinate_xz(point)
    if parsed is None:
        return None
    return parsed[0], feet_y, parsed[1]


def _coordinate_xz(value: Any) -> Point | None:
    if isinstance(value, dict):
        if "x" not in value or "z" not in value:
            return None
        x_value, z_value = value["x"], value["z"]
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        x_value, z_value = value
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        x_value, _, z_value = value
    else:
        return None

    x = _integer(x_value)
    z = _integer(z_value)
    if x is None or z is None:
        return None
    return x, z


def extract_candidate_anchors(
    manifest: dict,
    feet_y: int,
) -> AnchorResult:
    """从建筑入口和道路节点提取候选锚点。

    建筑只使用入口的 approach_world_pos，不把门方块或建筑中心
    自动当作玩家可站立位置。

    道路节点优先读取显式坐标。若节点没有坐标，则尝试使用相连道路段
    centerline 的首尾点推断；同一节点的推断坐标不一致时会报告问题。
    """
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary")

    candidates: list[Anchor] = []
    issues: list[AnchorIssue] = []
    skipped: list[AnchorIssue] = []
    used_ids: set[str] = set()

    def add(anchor: Anchor):
        if anchor.anchor_id in used_ids:
            issues.append(AnchorIssue(anchor.anchor_id, "duplicate anchor_id"))
            return
        used_ids.add(anchor.anchor_id)
        candidates.append(anchor)

    # 建筑入口锚点
    buildings = manifest.get("buildings", [])
    for building_index, (mapping_id, building) in enumerate(
        _records(buildings, ("instance_id",))
    ):
        building_id_value = building.get("instance_id", mapping_id)
        if building_id_value is None:
            issues.append(
                AnchorIssue(f"building_index:{building_index}", "missing instance_id")
            )
            continue

        building_id = str(building_id_value)
        entrances = building.get("entrances", [])
        primary_id = building.get("primary_entrance_id")

        for entrance_index, (entrance_mapping_id, entrance) in enumerate(
            _records(entrances, ("entrance_id", "id"))
        ):
            entrance_id_value = entrance.get(
                "entrance_id",
                entrance.get("id", entrance_mapping_id),
            )
            if entrance_id_value is None:
                # 稳定的内部 ID；source_id 仍保留真实建筑实例 ID。
                entrance_id_value = f"index_{entrance_index}"

            anchor_id = f"building:{building_id}:entrance:{entrance_id_value}"
            connected_segment = entrance.get("connected_road_segment_id")
            # 生成器保留所有门的语义信息，只有主入口保证铺有支路。
            # 旧清单未标明主次时沿用原来的严格校验。
            secondary = (
                entrance.get("is_primary") is not True
                and (primary_id is None or str(entrance_id_value) != str(primary_id))
                and (primary_id is not None or entrance.get("is_primary") is False)
            )
            optional = secondary and connected_segment is None
            role = entrance.get("role")
            if optional and role in ("interior", "upper_level", "damaged", "unknown"):
                skipped.append(AnchorIssue(anchor_id, f"non-navigable entrance role: {role}"))
                continue

            world_pos = _world_position(entrance.get("approach_world_pos"), feet_y)
            if world_pos is None:
                issues.append(AnchorIssue(anchor_id, "missing or invalid approach_world_pos"))
                continue

            if connected_segment is None:
                connected_segment = building.get("connected_road_segment_id")

            metadata = {
                "building_id": building_id,
                "entrance_id": str(entrance_id_value),
                "primary_entrance_id": (
                    str(primary_id) if primary_id is not None else None
                ),
                "entrance_index": entrance_index,
                "optional_entrance": optional,
            }

            add(
                Anchor(
                    anchor_id=anchor_id,
                    anchor_type="building_approach",
                    world_pos=world_pos,
                    source_id=building_id,
                    source_kind="building",
                    connected_road_segment_id=(
                        str(connected_segment) if connected_segment is not None else None
                    ),
                    metadata=metadata,
                )
            )

    # 道路节点：先读取显式坐标
    road_network = manifest.get("road_network", {})
    if not isinstance(road_network, dict):
        issues.append(AnchorIssue("road_network", "road_network must be an object"))
        return AnchorResult(candidates, issues, skipped)

    raw_nodes = road_network.get("nodes", [])
    raw_segments = road_network.get("segments", [])

    node_records = _records(raw_nodes, ("node_id", "id"))
    segment_records = _records(raw_segments, ("segment_id", "id"))

    node_positions: dict[str, WorldPoint] = {}
    node_records_by_id: dict[str, dict] = {}

    for mapping_id, node in node_records:
        node_id_value = node.get("node_id", node.get("id", mapping_id))
        if node_id_value is None:
            issues.append(AnchorIssue("road_node", "missing node_id"))
            continue

        node_id = str(node_id_value)
        node_records_by_id[node_id] = node
        position = _node_position(node, feet_y)
        if position is not None:
            node_positions[node_id] = position

    # 对缺少显式坐标的道路节点，使用道路段 centerline 首尾点推断。
    inferred_positions: dict[str, list[WorldPoint]] = {}
    for _, segment in segment_records:
        centerline = segment.get("centerline")
        if not isinstance(centerline, list) or len(centerline) < 2:
            continue

        from_id = _segment_node_id(segment.get("from_node"))
        to_id = _segment_node_id(segment.get("to_node"))

        if from_id is not None:
            point = _centerline_endpoint(segment, "from", feet_y)
            if point is not None:
                inferred_positions.setdefault(from_id, []).append(point)

        if to_id is not None:
            point = _centerline_endpoint(segment, "to", feet_y)
            if point is not None:
                inferred_positions.setdefault(to_id, []).append(point)

    for node_id, positions in inferred_positions.items():
        if node_id in node_positions:
            continue

        unique_positions = set(positions)
        if len(unique_positions) == 1:
            node_positions[node_id] = positions[0]
        else:
            issues.append(
                AnchorIssue(
                    f"road:{node_id}",
                    "cannot infer a unique node position from segment centerlines",
                )
            )

    for node_id, node in node_records_by_id.items():
        position = node_positions.get(node_id)
        if position is None:
            issues.append(
                AnchorIssue(f"road:{node_id}", "missing or ambiguous node position")
            )
            continue

        anchor_type = node.get("kind", node.get("type", "road_node"))
        add(
            Anchor(
                anchor_id=f"road:{node_id}",
                anchor_type=str(anchor_type),
                world_pos=position,
                source_id=node_id,
                source_kind="road_node",
                metadata={"node_id": node_id},
            )
        )

    return AnchorResult(candidates, issues, skipped)


def validate_anchors(
    candidates: list[Anchor],
    grid_map: Any,
    origin: tuple[int, int, int],
    feet_y: int,
) -> AnchorResult:
    """检查锚点是否位于地图范围内且真实可通行。"""
    if len(origin) != 3:
        raise ValueError("origin must contain three coordinates")

    ox, _, oz = origin
    valid_anchors: list[Anchor] = []
    issues: list[AnchorIssue] = []

    for anchor in candidates:
        wx, wy, wz = anchor.world_pos

        if wy != feet_y:
            issues.append(
                AnchorIssue(anchor.anchor_id, f"anchor y={wy}, expected feet_y={feet_y}")
            )
            continue

        grid_pos = (wx - ox, wz - oz)

        if not _in_bounds(grid_map, grid_pos):
            issues.append(AnchorIssue(anchor.anchor_id, "outside walkable map bounds"))
            continue

        if not _is_walkable(grid_map, grid_pos):
            issues.append(AnchorIssue(anchor.anchor_id, "anchor position is not walkable"))
            continue

        valid_anchors.append(
            Anchor(
                anchor_id=anchor.anchor_id,
                anchor_type=anchor.anchor_type,
                world_pos=anchor.world_pos,
                source_id=anchor.source_id,
                source_kind=anchor.source_kind,
                connected_road_segment_id=anchor.connected_road_segment_id,
                grid_pos=grid_pos,
                valid=True,
                metadata=anchor.metadata,
            )
        )

    return AnchorResult(valid_anchors, issues)


def extract_and_validate_anchors(
    manifest: dict,
    grid_map: Any,
    origin: tuple[int, int, int],
    feet_y: int,
) -> AnchorResult:
    """提取候选锚点并执行地图位置验证。"""
    extracted = extract_candidate_anchors(manifest, feet_y)
    validated = validate_anchors(extracted.anchors, grid_map, origin, feet_y)
    return AnchorResult(
        anchors=validated.anchors,
        issues=extracted.issues + validated.issues,
        skipped_entrances=extracted.skipped_entrances,
    )


def _in_bounds(grid_map: Any, point: Point) -> bool:
    if hasattr(grid_map, "in_bounds"):
        return bool(grid_map.in_bounds(point))

    grid = getattr(grid_map, "grid", None)
    if grid is None:
        raise TypeError("grid_map must provide in_bounds() or grid")

    x, z = point
    return 0 <= z < len(grid) and 0 <= x < len(grid[z])


def _is_walkable(grid_map: Any, point: Point) -> bool:
    if hasattr(grid_map, "is_walkable"):
        return bool(grid_map.is_walkable(point))

    grid = getattr(grid_map, "grid", None)
    if grid is None:
        raise TypeError("grid_map must provide is_walkable() or grid")

    x, z = point
    return bool(grid[z][x] == 1)
