"""构建、发布和独立校验原生结构库。"""

import hashlib
import json
import os
import re
import shutil
import stat
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

from .classifier import worldgen_templates
from .extractor import iter_structure_entries, parse_structure_path, read_template, template_record

SCHEMA_VERSION = 1


def _write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _load_json(path):
    try:
        return json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def write_structure_records(templates: Sequence[tuple[dict, bytes]], directory: Path) -> Path:
    """在指定目录按输入顺序写出原始字节和索引。"""
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for record, data in templates:
        destination = directory / record["structure_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        records.append(record)
    index = directory / "templates.json"
    _write_json(index, records)
    return index


def _statistics(records):
    categories = Counter()
    subcategories = defaultdict(Counter)
    candidates = 0
    for record in records:
        category = record["category"]
        categories[category] += 1
        subcategories[category][record["subcategory"]] += 1
        candidates += record["standalone_candidate"]
    return {"template_count": len(records), "standalone_candidate_count": candidates,
            "category_counts": dict(categories), "subcategory_counts": dict(subcategories)}


def _version(jar):
    try:
        data = jar.read("version.json")
    except KeyError:
        return None
    try:
        info = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"version.json: {exc}") from exc
    if isinstance(info, dict):
        for key in ("id", "name"):
            value = info.get(key)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError("version.json: 缺少有效的 id 或 name")


def _reject_link(path):
    # Windows 目录联接同样可能将发布目标引向库外。
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0)
                                     & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"{path}: 结构库路径包含链接")


def _nbt_paths(directory):
    root = directory / "structures"
    _reject_link(root)
    if not root.exists():
        return set()
    if not root.is_dir():
        raise ValueError(f"{root}: 需要目录")

    def raise_error(exc):
        raise exc

    found = set()
    for parent, dirs, files in os.walk(root, onerror=raise_error):
        for name in dirs:
            _reject_link(Path(parent) / name)
        for name in files:
            if name.lower().endswith(".nbt"):
                path = Path(parent) / name
                _reject_link(path)
                found.add(path.relative_to(directory))
    return found


def _check_fields(label, actual, expected):
    for key, value in expected.items():
        # JSON 中 true 与 1 的类型不同，Python 的 == 会将两者视为相等。
        if key not in actual or json.dumps(actual[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"{label}: {key} 与校验值不一致")


def _verify_originals(directory, parsed=None):
    metadata = _load_json(directory / "metadata.json")
    records = _load_json(directory / "templates.json")
    if not isinstance(metadata, dict) or not isinstance(records, list) or not records:
        raise ValueError("metadata.json 需要对象，templates.json 需要非空数组")
    _check_fields("metadata.json", metadata, {"schema_version": SCHEMA_VERSION})
    version = metadata.get("minecraft_version")
    if "minecraft_version" not in metadata or (version is not None and
                                               not (isinstance(version, str) and version.strip())):
        raise ValueError("metadata.json: minecraft_version 无效")
    digest = metadata.get("jar_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("metadata.json: jar_sha256 无效")
    hashes = metadata.get("structure_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("metadata.json: 缺少 structure_sha256 映射")
    disk_paths = _nbt_paths(directory)
    if "templates_sha256" in metadata:
        canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        _check_fields("metadata.json", metadata, {"templates_sha256": hashlib.sha256(canonical).hexdigest()})
    previous = ""
    seen = set()
    for i, record in enumerate(records):
        label = f"templates.json[{i}]"
        if not isinstance(record, dict) or not isinstance(record.get("template_id"), str):
            raise ValueError(f"{label}: 缺少有效的 template_id")
        tid = record["template_id"]
        namespace, sep, path = tid.partition(":")
        entry = f"data/{namespace}/structures/{path}.nbt"
        resource = parse_structure_path(entry)
        if not sep or resource is None or resource[0] != tid:
            raise ValueError(f"{label}: 无效的 template_id {tid!r}")
        if tid in seen or tid < previous:
            raise ValueError(f"{label}: {tid} 重复或未按 template_id 升序排列")
        previous = tid
        seen.add(tid)
        relative = resource[1]
        if relative != record.get("structure_path"):
            raise ValueError(f"{tid}: structure_path 应为 {relative}")
        if Path(relative) not in disk_paths:
            raise ValueError(f"{tid}: 缺少 {relative}")
        disk_paths.remove(Path(relative))
        data = (directory / relative).read_bytes()
        if hashes.get(tid) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"{tid}: {relative} 的 SHA-256 不一致")
        # 构建时已解析相同摘要的字节，独立 verify 则从落盘原件重建记录。
        expected = parsed[tid] if parsed is not None else template_record(entry, data)
        _check_fields(tid, record, expected)
        if record.keys() != expected.keys():
            raise ValueError(f"{tid}: 模板字段集合不一致")
    if disk_paths:
        raise ValueError(f"structures/ 存在未索引文件: {min(disk_paths)}")
    if hashes.keys() != seen:
        raise ValueError(f"structure_sha256 含多余条目: {min(hashes.keys() - seen)}")
    _check_fields("metadata.json", metadata, _statistics(records))
    return records, metadata


def _worldgen_statistics(candidates):
    return {
        "worldgen_template_count": len(candidates),
        "worldgen_tier_counts": dict(Counter(row["worldgen_tier"] for row in candidates)),
        "structure_kind_counts": dict(Counter(row["structure_kind"] for row in candidates)),
    }


def _verify_worldgen(directory, records, metadata):
    expected = worldgen_templates(records)
    rows = _load_json(directory / "worldgen_templates.json")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError(f"worldgen_templates.json: 应有 {len(expected)} 条候选记录")
    for row, reference in zip(rows, expected):
        label = f"worldgen_templates.json ({reference['template_id']})"
        if not isinstance(row, dict) or row.keys() != reference.keys():
            raise ValueError(f"{label}: 候选字段集合不一致")
        _check_fields(label, row, reference)
    _check_fields("metadata.json", metadata, _worldgen_statistics(expected))


def _verify(directory, parsed=None):
    records, metadata = _verify_originals(directory, parsed)
    _verify_worldgen(directory, records, metadata)
    return metadata


def verify(directory: Path) -> dict:
    """仅从输出目录读取索引、元数据和 NBT。"""
    return _verify(directory)


def _publish(stage, directory, paths=None):
    indexes = [Path("worldgen_templates.json"), Path("metadata.json")]
    stale = set()
    if paths is not None:
        stale = _nbt_paths(directory) - paths
        indexes.insert(0, Path("templates.json"))
    else:
        paths = set()
    backups = stage / "backups"
    journal = []
    try:
        # 元数据最后发布，只记录已成功修改的文件。
        for relative in [*sorted(paths), *sorted(stale), *indexes]:
            target = directory / relative
            source = stage / relative
            _reject_link(target)
            backup = None
            if target.exists():
                if relative in paths and target.read_bytes() == source.read_bytes():
                    continue
                backup = backups / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
            if relative in stale:
                target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
            journal.append((target, backup))
    except BaseException:
        for target, backup in reversed(journal):
            if backup is None:
                target.unlink()
            else:
                os.replace(backup, target)
        raise


def _write_worldgen(stage, records, metadata):
    candidates = worldgen_templates(records)
    metadata.update(_worldgen_statistics(candidates))
    _write_json(stage / "worldgen_templates.json", candidates)
    _write_json(stage / "metadata.json", metadata)


def filter_library(directory: Path) -> dict:
    """校验原始库后重建派生索引，也适用于尚无派生索引的旧库。"""
    stage = directory / ".mc-template-build"
    stage.mkdir()
    try:
        records, metadata = _verify_originals(directory)
        _write_worldgen(stage, records, metadata)
        _verify_worldgen(stage, records, _load_json(stage / "metadata.json"))
        _publish(stage, directory)
        return metadata
    finally:
        shutil.rmtree(stage)


def build(jar_path: Path, directory: Path) -> dict:
    """同盘暂存并自检，发布失败时回滚本次已修改的文件。"""
    directory.mkdir(parents=True, exist_ok=True)
    stage = directory / ".mc-template-build"
    # 独占暂存目录使两个构建无法交错发布。
    stage.mkdir()
    try:
        digest = hashlib.sha256()
        with jar_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
            with ZipFile(stream) as jar:
                version = _version(jar)
                templates = [read_template(jar, entry) for entry in iter_structure_entries(jar)]
        if not templates:
            raise ValueError(f"{jar_path}: 未找到原生结构模板")
        templates.sort(key=lambda pair: pair[0]["template_id"])
        write_structure_records(templates, stage)
        records = [r for r, _ in templates]
        metadata = {"schema_version": SCHEMA_VERSION, "minecraft_version": version,
                    "jar_sha256": digest.hexdigest(), **_statistics(records),
                    "structure_sha256": {r["template_id"]: hashlib.sha256(data).hexdigest()
                                         for r, data in templates}}
        _write_worldgen(stage, records, metadata)
        _verify(stage, {r["template_id"]: r for r in records})
        _publish(stage, directory, {Path(r["structure_path"]) for r in records})
        return metadata
    finally:
        shutil.rmtree(stage)
