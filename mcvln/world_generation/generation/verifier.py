"""Offline verification from the three published artifacts; no template library needed."""

import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from utils.nbt import read_root
from .anvil_exporter import DATA_VERSION, decode_region_blocks
from .geometry import approach, overlaps, road_box
from .layout import DISTRICT_SETBACK, INSTANCE_FIELDS, district_order, district_span
from .sampler import district
from .rotator import FORBIDDEN
from .spec import DISTRICT_LAYOUTS, THEMES, TOPOLOGIES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _manifest(path):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    keys = {"schema_version", "minecraft_version", "data_version", "seed", "library_jar_sha256",
            "topology", "theme", "spec", "world", "files", "buildings", "road_network"}
    require(manifest.keys() == keys and manifest["schema_version"] == 1 and
            manifest["minecraft_version"] == "1.16.5" and manifest["data_version"] == DATA_VERSION,
            "invalid manifest schema/version")
    require(re.fullmatch("[0-9a-f]{64}", manifest["library_jar_sha256"]), "invalid library JAR digest")
    require(manifest["files"] in ({"world_dir": name, "voxels_path": "voxels.npz"}
                                  for name in ("world", "save")), "invalid files")
    # A dataset may include plaza_grid saves even when the local generator predates that layout.
    saved_grid = manifest["files"]["world_dir"] == "save" and manifest["topology"] == "plaza_grid"
    require((manifest["topology"] in TOPOLOGIES or saved_grid) and manifest["theme"] in THEMES,
            "invalid theme/topology")
    spec, world = manifest["spec"], manifest["world"]
    require(spec.keys() == {"building_count", "quota", "style", "surface_y", "road_block", "border_margin",
                            "safe_lava"}, "missing or unexpected spec fields")
    bounds = world["bounds"]
    lo, hi, size = bounds["min"], bounds["max"], bounds["size"]
    require(len(size) == 3 and all(n > 0 and n % 16 == 0 for n in size)
            and len(lo) == 3 and lo[1] == 0 and size[1] <= 256 and all(n % 16 == 0 for n in lo)
            and hi == [a+b-1 for a, b in zip(lo, size)], "invalid world bounds")
    chunk_min = [lo[0] // 16, lo[2] // 16]
    chunk_max = [hi[0] // 16, hi[2] // 16]
    require(world["chunk_bounds"] == dict(min_chunk=chunk_min, max_chunk=chunk_max), "invalid chunk bounds")
    y = world["surface_y"]
    require(4 <= y <= 200 and world["feet_y"] == y+1 and spec["surface_y"] == y, "invalid surface_y")
    return manifest


def _voxels(path, world, spec):
    lo, size = world["bounds"]["min"], world["bounds"]["size"]
    y = world["surface_y"]
    with np.load(path / "voxels.npz", allow_pickle=False) as vox:
        grid, palette, names = vox["grid"], vox["palette"], vox["block_names"]
        origin, surface = vox["origin"], vox["surface_y"]
        require(origin.dtype == np.int32 and origin.tolist() == lo and surface.dtype == np.int32
                and surface.shape == () and surface == y, "invalid NPZ origin/surface_y")
    require(grid.dtype == np.uint16 and grid.shape == tuple(size), "invalid NPZ grid")
    require(palette.dtype.kind == names.dtype.kind == "U" and palette.ndim == 1
            and 0 < len(palette) <= 65536 and palette[0] == "minecraft:air" and grid.max() < len(palette),
            "invalid NPZ palette/indices")
    ids = {s: i for i, s in enumerate(palette.tolist())}
    require(len(ids) == len(palette) and names.tolist() == [s.split("[", 1)[0] for s in palette],
            "invalid NPZ block_names or duplicate states")
    banned = FORBIDDEN | ({"minecraft:lava"} if spec["safe_lava"] else set())
    require(not banned.intersection(names.tolist()), "forbidden block in NPZ palette")
    return grid, ids


def _level(path, manifest, grid, road):
    world = manifest["world"]
    lo, hi = world["bounds"]["min"], world["bounds"]["max"]
    y = world["surface_y"]
    spawn = world["spawn_pos"]
    with (path / manifest["files"]["world_dir"] / "level.dat").open("rb") as stream:
        data = read_root(stream)["Data"]
    settings = data["WorldGenSettings"]
    generator = settings["dimensions"]["minecraft:overworld"]["generator"]
    layers = [(str(layer["block"]), int(layer["height"])) for layer in generator["settings"]["layers"]]
    require(data["DataVersion"] == DATA_VERSION and settings["seed"] == manifest["seed"]
            and generator["type"] == "minecraft:flat" and layers == [
                ("minecraft:bedrock", 1), ("minecraft:dirt", y-1), ("minecraft:grass_block", 1)],
            "level.dat version/seed/superflat layers mismatch")
    ranges = [[0, 0], [1, y-1], [y, y]]
    require(world["superflat_layers"] == [dict(block=name if i < 2 else name+"[snowy=false]", y_range=ranges[i])
                                          for i, (name, _) in enumerate(layers)], "manifest superflat layers mismatch")
    require(spawn == [data["Spawn"+d] for d in "XYZ"] and spawn[1] == y+1
            and all(a <= p <= b for a, p, b in zip(lo, spawn, hi)) and y+2 <= hi[1], "invalid spawn")
    sx, _, sz = spawn
    require(grid[sx-lo[0], y, sz-lo[2]] == road and not grid[sx-lo[0], y+1:y+3, sz-lo[2]].any(),
            "spawn needs a road and two air blocks")


def _roads(manifest, by_id, grid, road):
    spec, world = manifest["spec"], manifest["world"]
    y, spawn = world["surface_y"], world["spawn_pos"]
    lo, hi = world["bounds"]["min"], world["bounds"]["max"]
    roads = manifest["road_network"]
    require(spec["road_block"] == world["road_block"] == roads["road_block"] and roads["surface_y"] == y,
            "road material/elevation mismatch")
    nodes = {n["node_id"]: n["world_pos"] for n in roads["nodes"]}
    segments = {s["segment_id"]: s for s in roads["segments"]}
    require(len(nodes) == len(roads["nodes"]) and len(segments) == len(roads["segments"]), "duplicate road ID")
    require(spawn in nodes.values() and roads["main_width"] == 3 and roads["spur_width"] == 2,
            "invalid spawn node or road widths")
    for sid, segment in segments.items():
        a, b = segment["centerline"]
        require(a == nodes[segment["from_node"]] and b == nodes[segment["to_node"]] and a[1] == b[1] == y+1,
                f"{sid}: invalid road nodes")
        require(segment["axis"] in ("x", "z") and segment["width"] in (1, 2, 3), f"{sid}: invalid road geometry")
        owner = segment["target_building_id"]
        if segment["kind"] == "main":
            require(segment["width"] == 3 and owner is None, f"{sid}: invalid main road")
        else:
            require(segment["kind"] == "spur" and owner in by_id and
                    segment["width"] == (1 if by_id[owner]["worldgen_tier"] == "prop" else 2),
                    f"{sid}: invalid spur")
        box = road_box((a[0], a[2]), (b[0], b[2]), segment["axis"], segment["width"])
        (x, z), (xx, zz) = box["min"], box["max"]
        require(box == segment["bbox_xz"] and lo[0] <= x <= xx <= hi[0] and lo[2] <= z <= zz <= hi[2],
                f"{sid}: invalid road bounds")
        require((grid[x-lo[0]:xx-lo[0]+1, y, z-lo[2]:zz-lo[2]+1] == road).all(), f"{sid}: road voxel mismatch")
    return segments


def _buildings(manifest, by_id, segments):
    spec, world, buildings = manifest["spec"], manifest["world"], manifest["buildings"]
    lo, hi = world["bounds"]["min"], world["bounds"]["max"]
    y = world["surface_y"]
    require(len(by_id) == len(buildings) and
            sum(b["worldgen_tier"] != "prop" for b in buildings) == spec["building_count"], "building count/IDs")
    for key, count in spec["quota"].items():
        require(sum(key in b["keywords"] for b in buildings) >= count, f"unsatisfied quota: {key}")
    for bid, b in by_id.items():
        require(all(k in b for k in INSTANCE_FIELDS) and b["rotation"] in (0, 90, 180, 270)
                and type(b["palette_index"]) is int and b["palette_index"] >= 0, f"{bid}: invalid template fields")
        low, high = b["bbox"]["min"], b["bbox"]["max"]
        box = b["footprint_xz"]
        require(low == b["origin"] and high == [a+s-1 for a, s in zip(low, b["size"])]
                and all(a <= c <= d <= e for a, c, d, e in zip(lo, low, high, hi))
                and box == dict(min=[low[0], low[2]], max=[high[0], high[2]])
                and low[1] == y+1-b["placement_ground_y"], f"{bid}: invalid building bounds")
        require(not any(overlaps(box, s["bbox_xz"]) for s in segments.values()), f"{bid}: road crosses footprint")
        entries = [e for e in b["entrances"] if e["is_primary"]]
        require(len(entries) == 1 and entries[0]["entrance_id"] == b["primary_entrance_id"], f"{bid}: primary ID")
        e = entries[0]
        for entry in b["entrances"]:
            points = [entry["world_pos"], *entry["door_world_positions"], *entry["connector_world_positions"]]
            require(all(len(p) == 3 and all(a <= v <= z for a, v, z in zip(low, p, high)) for p in points),
                    f"{bid}: entrance anchor outside building")
        ref = (e["connector_world_positions"] or [e["world_pos"]])[0]
        pos = approach(box, ref, e["outdoor_facing"], y+1)
        require(pos is not None and pos == e["approach_world_pos"], f"{bid}: invalid entrance approach")
        s = segments[e["connected_road_segment_id"]]
        require(s["kind"] == "spur" and s["target_building_id"] == bid and s["centerline"][1] == pos,
                f"{bid}: disconnected entrance")
        jx, _, jz = s["centerline"][0]
        dx, dz = jx-pos[0], jz-pos[2]
        direction = {"north": dz < 0 and dx == 0, "east": dx > 0 and dz == 0,
                     "south": dz > 0 and dx == 0, "west": dx < 0 and dz == 0}
        require(direction.get(e["outdoor_facing"]), f"{bid}: spur faces away from entrance")
    # Early maps lack labels. The first labeled maps always put rural lots in the west.
    if "district_layout" in world or any("district" in b for b in buildings):
        mode = world.get("district_layout", "rural_west")
        require(mode in DISTRICT_LAYOUTS, "invalid district layout")
        axis, first = district_order(mode)
        low, high = [], []
        for b in buildings:
            require(b.get("district") == district(b), f"{b['instance_id']}: incorrect district")
            start, end = district_span(b["footprint_xz"], axis)
            if b["district"] == first:
                low.append(end)
            else:
                high.append(start)
        if low and high:
            require(max(low) + 2 * DISTRICT_SETBACK <= min(high), "district layout or clearance mismatch")
        else:
            require("district_layout" not in world, "unexpected layout on a single-district map")
    for a, b in combinations(buildings, 2):
        gap = 2 if "prop" in (a["worldgen_tier"], b["worldgen_tier"]) else 4
        require(not overlaps(a["footprint_xz"], b["footprint_xz"], gap),
                f"footprint spacing: {a['instance_id']} and {b['instance_id']}")


def _regions(save, world, grid, ids):
    lo, size = world["bounds"]["min"], world["bounds"]["size"]
    chunk_min, chunk_max = world["chunk_bounds"]["min_chunk"], world["chunk_bounds"]["max_chunk"]
    expected = {(x, z) for x in range(chunk_min[0], chunk_max[0]+1)
                for z in range(chunk_min[1], chunk_max[1]+1)}
    for file in sorted((save / "region").glob("*.mca")):
        for (cx, cz), decoded in decode_region_blocks(file, ids, size[1]):
            require((cx, cz) in expected, f"unexpected chunk {(cx, cz)}")
            expected.remove((cx, cz))
            x, z = cx*16-lo[0], cz*16-lo[2]
            source = grid[x:x+16, :, z:z+16]
            if not np.array_equal(source, decoded):
                dx, dy, dz = np.argwhere(source != decoded)[0]
                raise ValueError(f"MCA/NPZ voxel mismatch at {(cx*16+dx, dy, cz*16+dz)}")
    if expected:
        raise ValueError(f"missing chunk {min(expected)}")


def verify_generated_map(map_dir):
    path = Path(map_dir)
    try:
        manifest = _manifest(path)
        spec, world = manifest["spec"], manifest["world"]
        grid, ids = _voxels(path, world, spec)
        road = ids[world["road_block"]]
        _level(path, manifest, grid, road)
        by_id = {b["instance_id"]: b for b in manifest["buildings"]}
        segments = _roads(manifest, by_id, grid, road)
        _buildings(manifest, by_id, segments)
        _regions(path / manifest["files"]["world_dir"], world, grid, ids)
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"invalid map field: {exc}") from exc
    return dict(status="ok", seed=manifest["seed"], topology=manifest["topology"], theme=manifest["theme"],
                building_count=spec["building_count"], prop_count=len(by_id)-spec["building_count"],
                world_bounds=world["bounds"])
