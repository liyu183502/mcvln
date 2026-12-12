import json

from .canvas import GRASS


def write_manifest(path, spec, digest, topology, theme, buildings, roads, spawn, canvas):
    lo = canvas.origin
    size = list(canvas.grid.shape)
    hi = [a + b - 1 for a, b in zip(lo, size)]
    chunks = {key: [p[0] // 16, p[2] // 16] for key, p in (("min_chunk", lo), ("max_chunk", hi))}
    y = spec.surface_y
    world = dict(surface_y=y, feet_y=y + 1, spawn_pos=spawn,
                 bounds=dict(min=lo, max=hi, size=size), chunk_bounds=chunks, road_block=spec.road_block,
                 superflat_layers=[dict(block="minecraft:bedrock", y_range=[0, 0]),
                                   dict(block="minecraft:dirt", y_range=[1, y-1]),
                                   dict(block=GRASS, y_range=[y, y])])
    if {b["district"] for b in buildings} == {"rural", "urban"}:
        world["district_layout"] = spec.district_layout
    fields = ("building_count", "quota", "style", "surface_y", "road_block", "border_margin", "safe_lava")
    manifest = dict(schema_version=1, minecraft_version="1.16.5", data_version=2586, seed=spec.seed,
                    library_jar_sha256=digest, topology=topology, theme=theme,
                    spec={k: getattr(spec, k) for k in fields}, world=world,
                    files=dict(world_dir="world", voxels_path="voxels.npz"),
                    buildings=buildings, road_network=roads)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest
