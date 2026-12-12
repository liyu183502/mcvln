"""枚举 JAR 中的结构条目，生成模板记录并保留原始 NBT。"""

import re
from collections.abc import Iterator
from io import BytesIO
from pathlib import PureWindowsPath
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from .classifier import classify_path, selection
from .nbt_reader import read_structure_stats

_ENTRY = re.compile(r"data/([^/]*)/structures?/(.*)\.nbt")


def parse_structure_path(entry: str) -> tuple[str, str] | None:
    """从 JAR 路径得到资源 ID 和相对输出路径，跳过其他资源。"""
    match = _ENTRY.fullmatch(entry)
    if match is None:
        return None
    namespace, path = match.groups()
    parts = [namespace, *path.split("/")]
    if any(
        not re.fullmatch(r"[a-z0-9_.-]+", part) or part in (".", "..")
        for part in parts
    ):
        raise ValueError(f"{entry}: 无效的资源路径")
    relative = f"structures/{namespace}/{path}.nbt"
    if any(part.endswith(".") or PureWindowsPath(part).is_reserved()
           for part in relative.split("/")):
        raise ValueError(f"{entry}: 无法在 Windows 上保留该路径")
    return f"{namespace}:{path}", relative


def iter_structure_entries(jar: ZipFile) -> Iterator[str]:
    """检查 ID 唯一性后按归档顺序返回结构条目名。"""
    sources = {}
    for info in jar.infolist():
        entry = info.filename
        parsed = parse_structure_path(entry)
        if parsed is None:
            continue
        template_id, _ = parsed
        if template_id in sources:
            raise ValueError(f"{entry}: 模板 ID {template_id} 与 {sources[template_id]} 重复")
        sources[template_id] = entry
    yield from sources.values()


def template_record(entry: str, data: bytes) -> dict:
    """从资源路径与原始压缩字节生成完整记录。"""
    parsed = parse_structure_path(entry)
    if parsed is None:
        raise ValueError(f"{entry}: 需要结构 NBT 条目")
    template_id, relative = parsed
    custom = template_id.startswith("mcvln:")
    classification = classify_path(template_id)
    village_house = classification["category"] == "village" and template_id.split("/")[-2] == "houses"
    use_street_links = village_house or classification["subcategory"] not in {
        "road", "road_end", "component", "decoration", "entity", "terrain_patch",
    }
    try:
        stats = read_structure_stats(BytesIO(data), use_street_links=use_street_links)
    except (ValueError, OSError, BadZipFile, EOFError, ZlibError, RuntimeError, KeyError) as exc:
        raise ValueError(f"{entry}: {exc}") from exc
    if custom:
        _validate_anchors(template_id, classification, stats)
    return {"template_id": template_id, "structure_path": relative, **classification,
            **selection(classification, stats["size"], custom=custom), **stats}


def _validate_anchors(template_id, classification, stats):
    """Reject edited structures that would be silently assigned a virtual entrance."""
    anchors = stats["jigsaws"]
    category, use = classification["category"], classification["subcategory"]
    if category == "road_structure" and use.startswith("inline_"):
        orientations = {j["orientation"] for j in anchors if j["name"] == "minecraft:road"}
        if not ({"north_up", "south_up"} <= orientations or {"east_up", "west_up"} <= orientations):
            raise ValueError(f"{template_id}: missing paired road ports")
        return
    if len(anchors) != 1 or not 0 <= anchors[0]["pos"][1] <= 3:
        raise ValueError(f"{template_id}: expected one ground connector at y=0..3")
    j = anchors[0]
    if category == "prop" or (use in {"statue", "bus_stop"} and j["name"] == "minecraft:bottom"):
        valid = j["name"] == "minecraft:bottom" and j["orientation"] == "down_south"
    else:
        valid = (j["name"] == "minecraft:building_entrance" and j["orientation"] == "south_up"
                 and j["final_state"] == "minecraft:air" and j["pos"][2] == stats["size"][2] - 1)
    if not valid:
        raise ValueError(f"{template_id}: invalid street or bottom connector")


def read_template(jar: ZipFile, entry: str) -> tuple[dict, bytes]:
    """从已枚举的条目读取统计记录和原始压缩字节。"""
    try:
        data = jar.read(entry)
    except (OSError, BadZipFile, EOFError, ZlibError, RuntimeError, KeyError) as exc:
        raise ValueError(f"{entry}: {exc}") from exc
    return template_record(entry, data), data
