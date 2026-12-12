"""Validated map request shared by the CLI and Python callers."""

import argparse
import json
import random
import secrets
from dataclasses import dataclass, field, fields
from pathlib import Path

from utils.config import DEFAULT_OUTPUT
from .block_registry import blocks_motion
from .rotator import FORBIDDEN, format_block_state, parse_block_state

STYLES = ("desert", "plains", "savanna", "snowy", "taiga")
THEMES = ("single_style", "mixed_style", "frontier_abandoned", "landmark_expedition")
LEGACY_TOPOLOGIES = ("plaza_hub", "crossroads", "multi_cluster")
TOPOLOGIES = (*LEGACY_TOPOLOGIES, "plaza_grid")
DISTRICT_LAYOUTS = ("rural_west", "rural_east", "rural_north", "rural_south", "rural_center", "urban_center")


@dataclass
class WorldSpec:
    output_dir: Path | None = None
    library: Path = DEFAULT_OUTPUT
    seed: int | None = 42
    topology: str = "plaza_grid"
    theme: str = "single_style"
    style: str | None = "plains"
    building_count: int = 60
    quota: dict = field(default_factory=dict)
    surface_y: int = 4
    road_block: str = "minecraft:grass_path"
    border_margin: int = 16
    safe_lava: bool = False
    overwrite: bool = False
    district_layout: str = "auto"

    def __post_init__(self):
        self.library = Path(self.library).resolve()
        if self.seed is None:
            self.seed = secrets.randbits(63)
        for key, low, high in (("seed", -(2**63), 2**63 - 1), ("building_count", 1, 60),
                               ("surface_y", 4, 200), ("border_margin", 8, None)):
            value = getattr(self, key)
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"invalid {key}: {value!r}")
        for key, options in (("style", (*STYLES, None)), ("topology", (*TOPOLOGIES, "auto")),
                             ("theme", (*THEMES, "auto")), ("district_layout", (*DISTRICT_LAYOUTS, "auto"))):
            if getattr(self, key) not in options:
                raise ValueError(f"invalid {key}: {getattr(self, key)!r}")
        if self.district_layout == "auto":
            # Keep district selection independent of template sampling and placement retries.
            self.district_layout = random.Random(f"district:{self.seed}").choice(DISTRICT_LAYOUTS)
        if not isinstance(self.quota, dict) or not all(
            isinstance(k, str) and type(v) is int and v >= 0 for k, v in self.quota.items()
        ):
            raise ValueError("quota must map keywords to nonnegative integers")
        self.quota = dict(sorted(self.quota.items()))
        self.building_count = max(self.building_count, sum(self.quota.values()))
        if self.building_count > 60:
            raise ValueError("quota exceeds the 60-building limit")
        if type(self.safe_lava) is not bool or type(self.overwrite) is not bool:
            raise ValueError("safe_lava and overwrite must be booleans")
        name, props = parse_block_state(self.road_block)
        if (not blocks_motion(name, props) or name in FORBIDDEN or
                name in {"minecraft:water", "minecraft:lava", "minecraft:bubble_column",
                         "minecraft:seagrass", "minecraft:tall_seagrass", "minecraft:kelp", "minecraft:kelp_plant"}):
            raise ValueError(f"invalid road_block for a 1.16.5 road: {name}")
        self.road_block = format_block_state(name, props)
        if self.output_dir is None:
            # This standalone CLI runs from mcvln/world_generation without package imports.
            root = Path(__file__).resolve().parents[3]
            self.output_dir = root / "dataset" / ".staging" / "maps" / f"map_{self.seed}"
        else:
            self.output_dir = Path(self.output_dir).expanduser().absolute()


def add_generate_args(parser):
    opts = parser.add_argument_group("世界生成参数")
    opts.add_argument("--district-layout", choices=("auto", *DISTRICT_LAYOUTS), default=argparse.SUPPRESS,
                      help="城乡相对位置，默认按种子随机选择")
    for name in ("library", "output-dir", "spec", "seed", "topology", "theme", "style",
                 "building-count", "quota", "surface-y", "road-block", "border-margin"):
        kind = int if name in {"seed", "building-count", "surface-y", "border-margin"} else str
        opts.add_argument("--" + name, type=kind, default=argparse.SUPPRESS)
    for name in ("safe-lava", "overwrite", "json-stdout"):
        opts.add_argument("--" + name, action="store_true", default=argparse.SUPPRESS)


def from_args(args):
    spec_fields = {f.name for f in fields(WorldSpec)}
    options = {k: v for k, v in vars(args).items() if k in spec_fields or k == "spec"}
    path = options.pop("spec", None)
    data = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(data, dict):
        raise ValueError("spec must be a JSON object")
    if "quota" in options:
        options["quota"] = json.loads(options["quota"])
    data.update(options)
    unknown = data.keys() - spec_fields
    if unknown:
        raise ValueError(f"unknown spec fields: {sorted(unknown)}")
    return WorldSpec(**data)
