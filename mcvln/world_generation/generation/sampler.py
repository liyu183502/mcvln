"""Seeded selection with explicit keyword quotas ahead of theme preferences."""

from collections import defaultdict
from dataclasses import dataclass

from .spec import STYLES, THEMES, LEGACY_TOPOLOGIES


def district(record):
    """Keep all variants and street furniture with their source collection."""
    return "urban" if record["template_id"].startswith("mcvln:") else "rural"


@dataclass
class Pick:
    record: dict
    palette_index: int

    @property
    def prop(self):
        return self.record["worldgen_tier"] == "prop"


def sample(spec, records, rng):
    records = sorted(records, key=lambda r: r["template_id"])
    # In the expanded library, keep legacy special structures available on
    # request without changing ordinary quotas or the automatic landmark pool.
    regular = records
    if any(district(r) == "urban" for r in records):
        regular = [r for r in records if not r["abandoned"]
                   and r["category"] not in {"ruined_portal", "shipwreck"}
                   and r["structure_kind"] != "camp_component"]
    abandoned = [r for r in records if r["worldgen_tier"] == "abandoned_building" and r["abandoned"]]
    available = [s for s in STYLES if any(r["style"] == s for r in abandoned)]
    topology = spec.topology
    if topology == "auto":
        # Keep existing auto requests reproducible, including their random draw order.
        topology = rng.choice(LEGACY_TOPOLOGIES[:2] if spec.building_count < 6 else LEGACY_TOPOLOGIES)
    theme = spec.theme
    full_quota = sum(spec.quota.values()) == spec.building_count
    if theme == "auto":
        can_abandon = available and (spec.style is None or spec.style in available) and not full_quota
        theme = rng.choices(THEMES, weights=(35, 30, 15 if can_abandon else 0, 20))[0]
    frontier = theme == "frontier_abandoned"
    if frontier and (not available or (spec.style and spec.style not in available)):
        raise ValueError(f"frontier_abandoned requires abandoned templates for style {spec.style!r}")
    style = spec.style or rng.choice(available if frontier else STYLES)
    abandoned = [r for r in abandoned if r["style"] == style]
    styles = [style]
    if theme == "mixed_style":
        styles.append(rng.choice([s for s in STYLES if s != style]))
    picks = []
    used = defaultdict(list)

    def choose(pool):
        if not pool:
            raise ValueError("template library lacks candidates for requested theme/style")
        def priority(r):
            return (len(used[r["template_id"]]), r["style"] not in styles,
                    r["abandoned"] and theme != "frontier_abandoned")
        best = min(map(priority, pool))
        r = rng.choice([r for r in pool if priority(r) == best])
        history = used[r["template_id"]]
        variants = list(range(r["palette_count"]))
        least = min(history.count(i) for i in variants)
        index = rng.choice([i for i in variants if history.count(i) == least]) if len(variants) > 1 else 0
        history.append(index)
        picks.append(Pick(r, index))
        return r

    quotas = []
    for key, count in sorted(spec.quota.items()):
        if count:
            pool = [r for r in regular if key in r["keywords"]]
            if not pool and regular is not records:
                pool = [r for r in records if key in r["keywords"]]
            if not pool:
                raise ValueError(f"no templates match quota keyword {key!r}")
            quotas.append((len(pool), key, count, pool))
    for _, key, count, pool in sorted(quotas):
        if frontier and full_quota and not any(p.record["abandoned"] for p in picks):
            compatible = [r for r in abandoned if key in r["keywords"]]
            if compatible:
                choose(compatible)
                count -= 1
        for _ in range(count):
            choose(pool)

    slots = spec.building_count - sum(not p.prop for p in picks)
    core = [r for r in records if r["worldgen_tier"] == "core_building" and r["style"] in styles]
    if slots and theme == "single_style" and topology in ("plaza_hub", "plaza_grid") and not any(
        p.record["subcategory"] == "town_center" for p in picks
    ):
        centers = [r for r in core if r["subcategory"] == "town_center"]
        if centers:
            choose(centers)
            slots -= 1
    if slots and theme == "landmark_expedition":
        landmarks = [r for r in regular if r["worldgen_tier"] == "special_landmark"]
        existing = [p for p in picks if p.record["worldgen_tier"] == "special_landmark"]
        for _ in range(min(slots, max(0, rng.randint(1, 2) - len(existing)))):
            choose([r for r in landmarks if r["structure_kind"] != "camp_component"])
            slots -= 1
        camp = [r for r in landmarks if r["structure_kind"] == "camp_component"]
        if camp and any("watchtower" in p.record["keywords"] for p in picks):
            for _ in range(min(slots, rng.randint(1, 2))):
                choose(camp)
                slots -= 1
    if theme == "mixed_style":
        present = {p.record["style"] for p in picks if not p.prop}
        for missing in [s for s in styles if s not in present][:slots]:
            choose([r for r in core if r["style"] == missing])
            slots -= 1
    needs_abandoned = frontier and not any(p.record["abandoned"] for p in picks)
    if needs_abandoned and not slots:
        raise ValueError("quota leaves no room for a frontier_abandoned building")
    for remaining in range(slots, 0, -1):
        if frontier and (not core or rng.random() < 0.3 or (remaining == 1 and needs_abandoned)):
            choose(abandoned)
            needs_abandoned = False
        else:
            choose(core)
    # Automatic decorations must not create a second district on their own.
    districts = {district(p.record) for p in picks if not p.prop}
    props = [r for r in records if r["worldgen_tier"] == "prop" and r["style"] == style
             and district(r) in districts]
    if props:
        for _ in range(min(8, max(2, spec.building_count // 3))):
            choose(props)
    return topology, theme, picks
