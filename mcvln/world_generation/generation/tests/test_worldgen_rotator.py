import json
import tempfile
import unittest
from pathlib import Path

import nbtlib as nbt

from utils.config import DEFAULT_JAR, DEFAULT_OUTPUT
from mc_template.exporter import build
from generation.geometry import rotate_pos
from generation.rotator import (FORBIDDEN, parse_block_state, read_template, rotate_properties,
                                  rotated_blocks, world_entity)


class RotatorTests(unittest.TestCase):
    def test_synthetic_cleaning_and_entities(self):
        names = ["jigsaw", "structure_void", "structure_block", "chest", "lava", "cave_air", "smooth_sandstone"]
        palette = [nbt.Compound(Name=nbt.String("minecraft:" + name)) for name in names]
        def block(x, index, **tags):
            return nbt.Compound(pos=nbt.List[nbt.Int]([x, 0, 0]), state=nbt.Int(index),
                                nbt=nbt.Compound({k: nbt.String(v) for k, v in tags.items()}))
        root = nbt.File(dict(size=nbt.List[nbt.Int]([9, 1, 1]), palette=nbt.List[nbt.Compound](palette),
                             blocks=nbt.List[nbt.Compound]([
                                 block(0, 3), block(0, 0, final_state=" minecraft:acacia_fence[north=true]] "),
                                 block(1, 1), block(2, 2), block(3, 3, id="minecraft:chest", LootTable="test",
                                                                 LootTableSeed="seed"), block(4, 4),
                                 block(5, 0, final_state="???"), block(6, 5),
                                 block(8, 6, id="minecraft:jigsaw", final_state="minecraft:air")])))
        result = {pos: (state, tag) for pos, state, tag in rotated_blocks(root, 0, 90, True)}
        self.assertEqual(result[0, 0, 0], ("minecraft:acacia_fence[east=true]", None))
        self.assertEqual(result[0, 0, 8], ("minecraft:smooth_sandstone", None))
        self.assertNotIn((0, 0, 1), result)
        self.assertNotIn((0, 0, 7), result)
        for z in (2, 5, 6):
            self.assertEqual(result[0, 0, z], ("minecraft:air", None))
        self.assertEqual(result[0, 0, 4], ("minecraft:magma_block", None))
        entity = result[0, 0, 3][1]
        translated = world_entity(entity, (-19, 9, 25))
        self.assertEqual(translated, dict(id="minecraft:chest", x=-19, y=9, z=25))
        self.assertIn("LootTable", entity)
        props = dict(axis="x", rotation="15", facing="north", hinge="left", shape="inner_right", west="low")
        self.assertEqual(rotate_properties(props, 90), dict(axis="z", rotation="3", facing="east",
                                                           hinge="left", shape="inner_right", north="low"))

    def test_all_candidate_rotations(self):
        library = DEFAULT_OUTPUT
        if not (library / "worldgen_templates.json").exists():
            if not DEFAULT_JAR.exists():
                self.skipTest("no template library or 1.16.5 JAR")
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            library = Path(tmp.name)
            build(DEFAULT_JAR, library)
        records = json.loads((library / "worldgen_templates.json").read_text(encoding="utf-8"))
        if library == DEFAULT_OUTPUT:
            self.assertEqual(len(records), 542)
            self.assertEqual(sum(r["template_id"].startswith("minecraft:") for r in records), 296)
            self.assertEqual(sum(r["template_id"].startswith("mcvln:") for r in records), 246)
        else:
            self.assertEqual(len(records), 296)  # Vanilla-only JAR fallback.
        directions = dict(north=(0, -1), east=(1, 0), south=(0, 1), west=(-1, 0))
        for r in records:
            root = read_template(library / r["structure_path"])
            for palette_index in range(r["palette_count"]):
                for angle in (0, 90, 180, 270):
                    with self.subTest(template=r["template_id"], palette=palette_index, rotation=angle):
                        entries = list(rotated_blocks(root, palette_index, angle, True))
                        for _, _, tag in entries:
                            if tag is not None:
                                self.assertNotIn(str(tag.get("id", "")), FORBIDDEN)
                        grid = {pos: s for pos, s, _ in entries}
                        names = {s.split("[", 1)[0] for s in grid.values()}
                        self.assertFalse(names & (FORBIDDEN | {"minecraft:lava"}))
                        for link in r["jigsaws"]:
                            if "acacia_fence[" in (link["final_state"] or ""):
                                pos = rotate_pos(link["pos"], r["size"], angle)
                                self.assertEqual(parse_block_state(grid[pos])[0], "minecraft:acacia_fence")
                        # Some abandoned structures contain originally damaged doors.
                        nav = r["palette_variants"][palette_index]["navigation_override"] or r
                        doors = {tuple(d["pos"]): d for d in nav["doors"]}
                        for (x, y, z), d in doors.items():
                            up = doors.get((x, y+1, z))
                            if (d["half"] == "lower" and up and up["half"] == "upper"
                                    and all(up[k] == d[k] for k in ("block", "facing", "hinge"))):
                                p = rotate_pos((x, y, z), r["size"], angle)
                                lower = parse_block_state(grid[p])[1]
                                upper = parse_block_state(grid[p[0], p[1]+1, p[2]])[1]
                                self.assertEqual(upper["half"], "upper")
                                self.assertEqual((lower["facing"], lower["hinge"]), (upper["facing"], upper["hinge"]))
                        for (x, y, z), state in grid.items():
                            if r["template_id"].startswith("mcvln:") and "half=" in state:
                                name, props = parse_block_state(state)
                                if props["half"] in ("lower", "upper"):
                                    delta = 1 if props["half"] == "lower" else -1
                                    partner, other = parse_block_state(grid[x, y+delta, z])
                                    self.assertEqual(partner, name)
                                    self.assertEqual(other, dict(props, half="upper" if delta == 1 else "lower"))
                            if "_bed[" in state and "part=foot" in state:
                                name, props = parse_block_state(state)
                                dx, dz = directions[props["facing"]]
                                head, hp = parse_block_state(grid[x+dx, y, z+dz])
                                self.assertEqual((head, hp["part"], hp["facing"]), (name, "head", props["facing"]))
