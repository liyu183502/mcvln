"""Clean structure blocks before rotating their positions and block states."""

import re
from copy import deepcopy

import nbtlib

from utils.blocks import AIR, VOID
from utils.nbt import final_grid, structure_palettes, read_root, structure_size
from .geometry import rotate_direction, rotate_pos

STATE = re.compile(r"([a-z0-9_.-]+:[a-z0-9_./-]+)(?:\[([a-z0-9_]+=[a-z0-9_-]+(?:,[a-z0-9_]+=[a-z0-9_-]+)*)\])?")
FORBIDDEN = {VOID, "minecraft:jigsaw", "minecraft:structure_block"}


def parse_block_state(state):
    match = STATE.fullmatch(state)
    if not match:
        raise ValueError(f"invalid block state: {state!r}")
    pairs = [item.split("=") for item in match[2].split(",")] if match[2] else []
    props = dict(pairs)
    if len(props) != len(pairs):
        raise ValueError(f"duplicate property: {state}")
    return match[1], props


def format_block_state(name, props):
    if not props:
        return str(name)
    return f"{name}[" + ",".join(f"{k}={props[k]}" for k in sorted(props)) + "]"


def rotate_properties(props, angle):
    result = {rotate_direction(str(k), angle): str(v) for k, v in props.items()}
    if "facing" in result:
        result["facing"] = rotate_direction(result["facing"], angle)
    if angle in (90, 270) and result.get("axis") in ("x", "z"):
        result["axis"] = "z" if result["axis"] == "x" else "x"
    # Rail shape is a direction pair. Preserve stair shapes such as inner_right.
    shape = result.get("shape", "")
    if shape in ("north_south", "east_west") and angle in (90, 270):
        result["shape"] = "east_west" if shape == "north_south" else "north_south"
    elif shape.startswith("ascending_"):
        result["shape"] = "ascending_" + rotate_direction(shape[10:], angle)
    elif shape in ("north_east", "north_west", "south_east", "south_west"):
        parts = [rotate_direction(d, angle) for d in shape.split("_")]
        result["shape"] = "_".join(parts if parts[0] in ("north", "south") else parts[::-1])
    if result.get("rotation", "").isdigit():
        result["rotation"] = str((int(result["rotation"]) + angle // 90 * 4) % 16)
    return result


def _final_state(entity):
    state = str(entity.get("final_state", "")).strip()
    excess = state.count("]") - state.count("[")
    while excess > 0 and state.endswith("]"):
        state = state[:-1]
        excess -= 1
    try:
        return parse_block_state(state)
    except ValueError:
        return "minecraft:air", {}


def rotated_blocks(root, palette_index, angle, safe_lava=False):
    size = structure_size(root)
    palettes = structure_palettes(root)
    palette = palettes[palette_index]
    states = [(str(p["Name"]), rotate_properties(p.get("Properties", {}), angle))
              for p in palette]
    formatted = [format_block_state(*state) for state in states]
    for pos, i in final_grid(root, size, palettes).items():
        block = root["blocks"][i]
        index = int(block["state"])
        name, _ = states[index]
        state = formatted[index]
        entity = block.get("nbt")
        if name == "minecraft:jigsaw":
            name, props = _final_state(entity or {})
            state = format_block_state(name, rotate_properties(props, angle))
            entity = None
        if name == VOID:
            continue
        if entity is not None and str(entity.get("id", "")) in FORBIDDEN:
            entity = None
        if name in AIR or name in FORBIDDEN:
            state, entity = "minecraft:air", None
        elif safe_lava and name == "minecraft:lava":
            state, entity = "minecraft:magma_block", None
        yield rotate_pos(pos, size, angle), state, entity


def read_template(path):
    with path.open("rb") as stream:
        return read_root(stream)


def world_entity(entity, pos):
    entity = deepcopy(entity)
    entity.pop("LootTable", None)
    entity.pop("LootTableSeed", None)
    for key, coord in zip("xyz", pos):
        entity[key] = nbtlib.Int(coord)
    return entity
