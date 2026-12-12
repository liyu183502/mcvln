"""Orthogonal streets and frontage placement. All boxes use inclusive coordinates."""

from collections import Counter
from dataclasses import dataclass
from math import ceil, inf, sqrt

from .geometry import (DIRECTIONS, approach, overlaps, road_box, rotate_direction, rotate_pos,
                       rotated_size, rotation_to)
from .sampler import district

# Leave the dividing street and its verges free of building footprints.
DISTRICT_SETBACK = 4

INSTANCE_FIELDS = ("template_id", "worldgen_tier", "structure_kind", "category", "subcategory",
                   "style", "abandoned", "keywords", "placement_ground_y", "placement_ground_source")


def district_order(mode):
    """Return the split axis (None for square rings) and the low/inner district."""
    if mode.endswith("_center"):
        return None, mode.split("_")[0]
    axis = 0 if mode in ("rural_west", "rural_east") else 1
    return axis, "rural" if mode in ("rural_west", "rural_north") else "urban"


def district_span(box, axis):
    """Project the whole footprint onto X, Z or square radius from the origin."""
    lo, hi = box["min"], box["max"]
    if axis is not None:
        return lo[axis], hi[axis]
    return max(0, max(lo), -min(hi)), max(max(hi), -min(lo))


def local_entrances(pick):
    r = pick.record
    nav = r["palette_variants"][pick.palette_index]["navigation_override"] or r
    entries = list(nav["entrances"])
    for role in ("street_entrance", "street_connection", "exterior_candidate"):
        for i, entry in enumerate(entries):
            if entry["role"] == role and entry["outdoor_facing"] in DIRECTIONS:
                return entries, i
    sx, _, sz = r["size"]
    entries.append(dict(role="virtual_front", pos=[sx // 2, r["placement_ground_y"], sz - 1],
                        outdoor_facing="south", door_facing=None, connector_positions=[], door_positions=[]))
    return entries, len(entries) - 1


def instance(pick, entries, primary, facing, x, z, feet, number):
    r = pick.record
    angle = rotation_to(entries[primary]["outdoor_facing"], facing)
    size = rotated_size(r["size"], angle)
    origin = [x, feet - r["placement_ground_y"], z]
    bbox = {"min": origin, "max": [o + s - 1 for o, s in zip(origin, size)]}
    footprint = {k: [v[0], v[2]] for k, v in bbox.items()}
    identifier = f"bldg_{number:03d}"

    def world(pos):
        return [a + b for a, b in zip(origin, rotate_pos(pos, r["size"], angle))]

    entrances = []
    for i, entry in enumerate(entries):
        connectors = [world(p) for p in entry["connector_positions"]]
        pos = world(entry["pos"])
        direction = rotate_direction(entry["outdoor_facing"], angle)
        entrances.append(dict(entrance_id=f"{identifier}_ent_{i}", is_primary=i == primary,
                              role=entry["role"], world_pos=pos,
                              door_world_positions=[world(p) for p in entry["door_positions"]],
                              connector_world_positions=connectors,
                              door_facing=rotate_direction(entry["door_facing"], angle),
                              outdoor_facing=direction, connected_road_segment_id=None,
                              approach_world_pos=approach(footprint, (connectors or [pos])[0], direction, feet)))
    return dict(**{k: r[k] for k in INSTANCE_FIELDS},
                **{k: r[k] for k in ("name_en", "building_ref") if k in r}, instance_id=identifier,
                district=district(r), origin=origin, size=list(size), bbox=bbox, footprint_xz=footprint, rotation=angle,
                palette_index=pick.palette_index, entrances=entrances,
                primary_entrance_id=entrances[primary]["entrance_id"])


@dataclass
class Street:
    axis: str
    fixed: int
    lo: int
    hi: int
    grow_lo: bool = False
    grow_hi: bool = False
    group: int = 0
    pivot: int = 0
    frontage: bool = True

    def point(self, along):
        return (along, self.fixed) if self.axis == "x" else (self.fixed, along)

    def reserved(self, reach):
        a = self.point(self.lo - reach if self.grow_lo else self.lo)
        b = self.point(self.hi + reach if self.grow_hi else self.hi)
        return road_box(a, b, self.axis, 3)


def _network(streets, spurs, spawn, spec):
    # Split streets at crossings and spur junctions so shared positions have one node ID.
    feet = spec.surface_y + 1
    points = {spawn}
    points.update(a for a, _, _, _ in spurs)
    for s in streets:
        points.update((s.point(s.lo), s.point(s.hi)))
        if s.axis == "x":
            for t in streets:
                if t.axis == "z" and s.lo <= t.fixed <= s.hi and t.lo <= s.fixed <= t.hi:
                    points.add((t.fixed, s.fixed))
    nodes, segments = {}, []

    def node(p, kind="intersection", owner=None):
        if p not in nodes:
            nodes[p] = dict(node_id=f"node_{len(nodes):03d}", kind=kind, world_pos=[p[0], feet, p[1]])
        if owner:
            nodes[p].update(kind=kind, building_id=owner)
        elif kind == "spur_junction":
            nodes[p]["kind"] = kind
        return nodes[p]["node_id"]

    def segment(a, b, axis, kind, width, owner=None):
        sid = f"road_{kind}_{len(segments) + 1:03d}"
        start = node(a, "spur_junction" if owner else "intersection")
        end = node(b, "building_approach" if owner else "intersection", owner)
        segments.append(dict(segment_id=sid, kind=kind, axis=axis, from_node=start, to_node=end,
                             width=width, centerline=[nodes[a]["world_pos"], nodes[b]["world_pos"]],
                             bbox_xz=road_box(a, b, axis, width), target_building_id=owner))
        return sid

    for s in streets:
        along = 0 if s.axis == "x" else 1
        cuts = sorted(p for p in points if p[1-along] == s.fixed and s.lo <= p[along] <= s.hi)
        for a, b in zip(cuts, cuts[1:]):
            segment(a, b, s.axis, "main", 3)
    for a, b, axis, building in spurs:
        entry = next(e for e in building["entrances"] if e["is_primary"])
        width = 1 if building["worldgen_tier"] == "prop" else 2
        entry["connected_road_segment_id"] = segment(a, b, axis, "spur", width, building["instance_id"])
    return dict(road_block=spec.road_block, surface_y=spec.surface_y, main_width=3, spur_width=2,
                nodes=list(nodes.values()), segments=segments)


def _grid_streets(ring, blocks, spacing, rng):
    """Plan a square perimeter, variable block widths and four plaza approaches."""
    radius = blocks * spacing // 2

    def coordinates():
        return [-radius] + [i * spacing - radius + (0 if 2 * i == blocks else rng.randint(-2, 2))
                            for i in range(1, blocks)] + [radius]

    xs, zs = coordinates(), coordinates()
    streets = list(ring)
    # For even grids the central cross stops on the plaza ring. Odd grids have
    # four short links from the enclosing block instead of a road through town hall.
    for axis, along, across, left, right in (
            ("x", xs, zs, ring[2].fixed, ring[3].fixed),
            ("z", zs, xs, ring[0].fixed, ring[1].fixed)):
        for fixed in across:
            if fixed == 0:
                continue
            for lo, hi in zip(along, along[1:]):
                streets.append(Street(axis, fixed, lo, hi))
        # Leave a gap for the plaza, splitting the other sections at every block.
        cuts = ([v for v in along if v != 0] if blocks % 2 == 0
                else along[blocks // 2:blocks // 2 + 2])
        for lo, hi in zip(cuts, cuts[1:]):
            if lo < 0 < hi:
                streets.extend((Street(axis, 0, lo, left), Street(axis, 0, right, hi)))
            else:
                streets.append(Street(axis, 0, lo, hi))
    return streets


def _streets(spec, topology, remaining, grid, rng, mixed):
    feet = spec.surface_y + 1
    buildings, spurs = [], []
    spawn = (0, 0)
    ring_count = 0
    groups = 1
    if topology == "crossroads":
        streets = [Street(axis, 0, -4, 4, True, True) for axis in ("x", "z")]
    elif topology in ("plaza_hub", "plaza_grid"):
        # On mixed maps the plaza is shared. Site the village center on a
        # rural lot instead of pinning a vanilla building in the urban district.
        center = None if mixed else next(
            (p for p in remaining if p.record["subcategory"] == "town_center"), None)
        x0, x1, z0, z1 = -4, 4, -4, 4
        if center:
            remaining.remove(center)
            entries, i = local_entrances(center)
            angle = rotation_to(entries[i]["outdoor_facing"], "south")
            sx, _, sz = rotated_size(center.record["size"], angle)
            b = instance(center, entries, i, "south", -(sx // 2), -(sz // 2), feet, 1)
            buildings.append(b)
            xmin, zmin = b["footprint_xz"]["min"]
            xmax, zmax = b["footprint_xz"]["max"]
            x0, x1, z0, z1 = xmin - 3, xmax + 3, zmin - 3, zmax + 3
            ax, _, az = b["entrances"][i]["approach_world_pos"]
            spurs.append(((ax, z1), (ax, az), "z", b))
            spawn = (0, z1)
        streets = [Street("x", z0, x0, x1), Street("x", z1, x0, x1),
                   Street("z", x0, z0, z1), Street("z", x1, z0, z1)]
        if grid:
            streets = _grid_streets(streets, *grid, rng)
        else:
            streets.extend((Street("x", z0, x0, x0, grow_lo=True, pivot=x0),
                            Street("x", z1, x1, x1, grow_hi=True, pivot=x1)))
        if not center:
            streets.append(Street("x", 0, x0, x1, frontage=False))
        ring_count = 4
        remaining.sort(key=lambda p: (p.prop, p.record["subcategory"] in ("farm", "animal_pen")
                                      or p.record["worldgen_tier"] == "special_landmark"))
        if grid:
            # Reserve the most restrictive lots first. Props fill small gaps last.
            remaining.sort(key=lambda p: (p.prop, -p.record["size"][0] * p.record["size"][2]))
        if mixed:
            remaining.sort(key=lambda p: p.record["subcategory"] != "town_center")
    else:
        groups = 3 if spec.building_count >= 12 else 2
        middle = groups // 2 if mixed and spec.district_layout.endswith("_center") else 0
        centers = [(i * 52, (i % 2) * 12) for i in range(-middle, groups - middle)]
        streets = [Street("z", x, z - 4, z + 4, True, True, i, pivot=z) for i, (x, z) in enumerate(centers)]
        for i, ((x, z), (nx, _)) in enumerate(zip(centers, centers[1:])):
            streets.append(Street("x", z, x, nx, frontage=False))
            streets[i + 1].lo = min(streets[i + 1].lo, z)
            streets[i + 1].hi = max(streets[i + 1].hi, z)
        streets.extend(Street("x", z, x-8, x, group=i) for i, (x, z) in enumerate(centers))
        remaining.sort(key=lambda p: (p.record["worldgen_tier"] == "special_landmark",
                                      p.record["abandoned"], p.prop))

    # Transpose the streets before computing lot rotations, doorways and spurs.
    # Mixed maps have a shared junction at (0, 0) and no pre-placed buildings.
    if mixed and spec.district_layout in ("rural_north", "rural_south"):
        for street in streets:
            street.axis = "z" if street.axis == "x" else "x"
    return streets, ring_count, groups, buildings, spurs, spawn


def _lanes(streets, group, ring_count, prefer_ring, template_id, loads, directions, rng, radius=None):
    lanes = []
    for j, s in enumerate(streets):
        if not s.frontage or s.group != group:
            continue
        facings = ("south", "north") if s.axis == "x" else ("east", "west")
        if j < ring_count:
            facings = (facings[j % 2],)
        for facing in facings:
            if radius is not None and ((s.fixed == -radius and facing in ("east", "south")) or
                                       (s.fixed == radius and facing in ("west", "north"))):
                continue
            ends = [-1, 1] if s.grow_lo and s.grow_hi else [-1] if s.grow_lo else [1]
            for sign in ends:
                lane = (j, facing, sign)
                outer = bool(ring_count) and ((j < ring_count) != prefer_ring)
                lanes.append(((outer, directions[template_id, facing],
                               loads[lane], rng.random()), lane))
    return [lane for _, lane in sorted(lanes)]


def _find_lot(s, facing, sign, pick, anchor, setback, reach, reserved, buildings, feet, radius, limits):
    along = 0 if s.axis == "x" else 1
    angle = rotation_to(anchor["outdoor_facing"], facing)
    sx, _, sz = rotated_size(pick.record["size"], angle)
    local = rotate_pos((anchor["connector_positions"] or [anchor["pos"]])[0], pick.record["size"], angle)
    offset = local[2 * along]
    depth = sz if along == 0 else sx
    near = s.fixed - setback - depth + 1 if facing in ("east", "south") else s.fixed + setback
    axis, lower, upper = limits
    if axis is not None and axis != along and not lower <= near <= upper - depth + 1:
        return None
    movable = s.grow_lo if sign < 0 else s.grow_hi
    if movable:
        # Start at the original street junction, then scan outward past occupied lots.
        candidates = range(s.pivot, s.pivot + sign * reach, sign)
    else:
        candidates = sorted(range(s.lo, s.hi + 1), key=lambda q: abs(q - (s.lo+s.hi)//2))
    for q in candidates:
        x, z = (q - offset, near) if along == 0 else (near, q - offset)
        box = {"min": [x, z], "max": [x + sx - 1, z + sz - 1]}
        lo, hi = district_span(box, axis)
        if lo < lower or hi > upper:
            continue
        if radius is not None and (min(box["min"]) <= -radius or max(box["max"]) >= radius):
            continue
        if any(overlaps(box, r) for r in reserved):
            continue
        if any(overlaps(box, b["footprint_xz"], 2 if pick.prop or b["worldgen_tier"] == "prop" else 4)
               for b in buildings):
            continue
        a = s.point(q)
        end = approach(box, [a[0], feet, a[1]], facing, feet)
        bpos = (end[0], end[2])
        spur_axis = "z" if along == 0 else "x"
        spur = road_box(a, bpos, spur_axis, 1 if pick.prop else 2)
        if any(overlaps(spur, b["footprint_xz"]) for b in buildings):
            continue
        if movable:
            edge = box["min" if sign < 0 else "max"][along] + 4 * sign
            s.lo, s.hi = min(s.lo, edge), max(s.hi, edge)
        return x, z, a, bpos, spur_axis, spur
    return None


def _lot_area(pick):
    sx, _, sz = pick.record["size"]
    return (sx + 8) * (sz + 8)


def _grid_split(streets, grid, share, first, second, axis):
    blocks, spacing = grid
    radius = blocks * spacing // 2

    def min_width(side):
        # Leave room for the widest mandatory lot even with a very skewed quota.
        return max(min(p.record["size"][::2]) for p in side) + DISTRICT_SETBACK + 7

    if axis is None:
        # Area grows with the square of the inner radius.
        target = round(sqrt(share) * radius)
        return max(min_width(first), min(target, radius - min_width(second)))
    # Prefer a through road to a cut through the middle of a block.
    target = round((2 * share - 1) * radius)
    parallel = "z" if axis == 0 else "x"
    roads = {s.fixed for s in streets if s.axis == parallel and 4 < abs(s.fixed) < radius}
    nearest = min(roads | {0}, key=lambda x: (abs(x - target), x))
    split = nearest if abs(nearest - target) <= min(radius // 5, spacing // 3) else target
    return max(min_width(first) - radius, min(split, radius - min_width(second)))


def _frontages(remaining, streets, groups, grid, mode, buildings):
    """Assign contiguous bands along the split axis or around the origin."""
    if mode is None:
        for i, pick in enumerate(remaining):
            yield pick, i * groups // len(remaining), (0, -inf, inf)
        return

    axis, low = district_order(mode)
    first = [p for p in remaining if district(p.record) == low]
    second = [p for p in remaining if district(p.record) != low]
    if axis is None and not grid:
        # Unbounded streets grow with occupancy. Measure the finished core
        # before starting any peripheral lot, including street furniture.
        for i, pick in enumerate(first):
            group = groups // 2 if len(first) < 12 else i % groups
            yield pick, group, (None, -inf, inf)
        edge = max(district_span(b["footprint_xz"], None)[1] for b in buildings)
        for i, pick in enumerate(second):
            yield pick, i % groups, (None, edge + 2 * DISTRICT_SETBACK, inf)
        return

    share = sum(map(_lot_area, first)) / sum(map(_lot_area, remaining))
    split = _grid_split(streets, grid, share, first, second, axis) if grid else 0
    left = right = range(groups)
    if groups > 1:
        # The first streets in multi_cluster are the parallel cluster axes.
        cut = max(1, min(groups - 1, round(share * groups)))
        left, right = range(cut), range(cut, groups)
        split = (streets[cut - 1].fixed + streets[cut].fixed) // 2
    sides = [(first, left, (axis, -inf, split - DISTRICT_SETBACK)),
             (second, right, (axis, split + DISTRICT_SETBACK, inf))]
    if low == "urban":
        sides.reverse()  # Keep the village center first on mixed grids.
    for side, clusters, limits in sides:
        for i, pick in enumerate(side):
            yield pick, clusters[i * len(clusters) // len(side)], limits


def _place(spec, topology, picks, rng, grid=None):
    feet = spec.surface_y + 1
    remaining = list(picks)
    mixed = len({district(p.record) for p in remaining}) > 1
    streets, ring_count, groups, buildings, spurs, spawn = _streets(spec, topology, remaining, grid, rng, mixed)
    radius = grid[0] * grid[1] // 2 if grid else None
    reach = sum(max(p.record["size"]) + 20 for p in picks) + 80
    spur_boxes = [road_box(a, b, axis, 2) for a, b, axis, _ in spurs]
    reserved = [s.reserved(reach) for s in streets]
    loads, directions = Counter(), Counter()
    mode = spec.district_layout if mixed else None
    for index, (pick, group, limits) in enumerate(_frontages(remaining, streets, groups, grid, mode, buildings)):
        entries, primary = local_entrances(pick)
        setback = rng.randint(2, 3) if pick.prop else rng.randint(4, 7)
        tid = pick.record["template_id"]
        lanes = _lanes(streets, group, ring_count, index < 8, tid, loads, directions, rng, radius)
        for lane in lanes:
            j, facing, sign = lane
            lot = _find_lot(streets[j], facing, sign, pick, entries[primary], setback, reach,
                            reserved + spur_boxes, buildings, feet, radius, limits)
            if lot is None:
                continue
            x, z, junction, end, axis, box = lot
            building = instance(pick, entries, primary, facing, x, z, feet, len(buildings) + 1)
            buildings.append(building)
            spurs.append((junction, end, axis, building))
            spur_boxes.append(box)
            loads[lane] += 1
            directions[tid, facing] += 1
            break
        else:
            if grid:
                return None
            raise ValueError(f"no available frontage for {pick.record['template_id']}")
    return buildings, _network(streets, spurs, spawn, spec), [spawn[0], feet, spawn[1]]


def layout(spec, topology, picks, rng):
    if topology != "plaza_grid":
        return _place(spec, topology, picks, rng)
    count = spec.building_count
    blocks = 1 if count <= 10 else 2 if count <= 25 else 3 if count <= 45 else 4
    # Estimate occupied area including access and spacing. Increase both axes
    # together on failure, rebuilding the street reservation and all lots.
    area = sum(map(_lot_area, picks))
    spacing = max(36, 2 * ceil(sqrt(area) / (2 * blocks)))
    # Large footprints (e.g. ships) need room for their approaches even
    # on single-district grids. Keep the initial spacing and retry order.
    largest = max(max(p.record["size"][::2]) for p in picks)
    growth = max(32, 2 * (largest + 8))
    if spec.district_layout.endswith("_center") and len({district(p.record) for p in picks}) > 1:
        # A one-block grid needs two full depths of lots between plaza and perimeter.
        growth *= 2
    for extra in range(0, growth + 1, 4):
        result = _place(spec, topology, picks, rng, (blocks, spacing + extra))
        if result is not None:
            return result
    raise ValueError(f"plaza_grid: could not place {count} buildings in {blocks}x{blocks} blocks")
