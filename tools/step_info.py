#!/usr/bin/env python3
"""Read assembly structure and geometry from a STEP file. Needs only NumPy.

Reports each part's position, its size, and its cylindrical surfaces. Cylinders
are the useful part for kinematics: shafts and holes mark possible joint axes.
All coordinates are in the top-level assembly frame, in millimeters.

    python tools/step_info.py FILE                        # summary and part list
    python tools/step_info.py FILE --tree                 # assembly hierarchy
    python tools/step_info.py FILE --part 'Upper_arm'     # one part's cylinders
    python tools/step_info.py FILE --part 'STS3215' --min-radius 2
    python tools/step_info.py FILE --between A 3 B 0      # distance between axes
    python tools/step_info.py FILE --json parts.json      # export everything

--part, and A and B in --between, are regexes matched against the full instance
path. For --between, each regex must match exactly one part, and the number is
the cylinder index that --part prints.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


class Ref(int):
    """A reference to another entity, such as #123."""


class Enum(str):
    """A STEP enumeration or boolean, such as .T. or .MILLI."""


_STATEMENT = re.compile(r"'(?:[^']|'')*'|/\*.*?\*/|;", re.S)
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)")
_KEYWORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_X2 = re.compile(r"\\X2\\((?:[0-9A-Fa-f]{4})+)\\X0\\")
NEARLY_PARALLEL_DEG = 2.0


def decode_name(text):
    """Decode STEP's \\X2\\ escapes, used for non-ASCII part names."""
    return _X2.sub(lambda m: bytes.fromhex(m.group(1)).decode("utf-16-be"), text)


def split_statements(text):
    """Split the DATA section on semicolons outside strings, dropping comments."""
    parts, buffer, last = [], [], 0
    for match in _STATEMENT.finditer(text):
        token = match.group(0)
        if token == ";":
            buffer.append(text[last:match.start()])
            parts.append("".join(buffer))
            buffer = []
            last = match.end()
        elif token.startswith("/*"):
            buffer.append(text[last:match.start()])
            last = match.end()
    return parts


def skip_space(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def parse_value(s, i):
    i = skip_space(s, i)
    c = s[i]
    if c == "#":
        j = i + 1
        while j < len(s) and s[j].isdigit():
            j += 1
        return Ref(s[i + 1:j]), j
    if c == "'":
        j = i + 1
        while True:
            j = s.index("'", j)
            if s[j + 1:j + 2] == "'":
                j += 2
            else:
                # Long strings wrap across lines in the file, so rejoin them.
                raw = s[i + 1:j].replace("\r", "").replace("\n", "")
                return decode_name(raw.replace("''", "'")), j + 1
    if c == "(":
        return parse_list(s, i)
    if c == "$" or c == "*":
        return None, i + 1
    if c == ".":
        number = _NUMBER.match(s, i)
        if number:
            return float(number.group(0)), number.end()
        j = s.index(".", i + 1)
        return Enum(s[i + 1:j]), j + 1
    number = _NUMBER.match(s, i)
    if number:
        return float(number.group(0)), number.end()
    keyword = _KEYWORD.match(s, i)
    if keyword:  # Typed value, such as LENGTH_MEASURE(1.0).
        return parse_list(s, keyword.end())
    raise ValueError(f"cannot parse STEP value near: {s[i:i + 40]!r}")


def parse_list(s, i):
    i = skip_space(s, i) + 1
    values = []
    while True:
        i = skip_space(s, i)
        if s[i] == ")":
            return values, i + 1
        if s[i] == ",":
            i += 1
            continue
        value, i = parse_value(s, i)
        values.append(value)


def parse_entity(body):
    """Return {TYPE: args}. Complex entities produce several types."""
    i = skip_space(body, 0)
    types = {}
    if body[i] == "(":
        i += 1
        while True:
            i = skip_space(body, i)
            if body[i] == ")":
                return types
            keyword = _KEYWORD.match(body, i)
            args, i = parse_list(body, keyword.end())
            types[keyword.group(0)] = args
    keyword = _KEYWORD.match(body, i)
    args, _ = parse_list(body, keyword.end())
    types[keyword.group(0)] = args
    return types


def load_entities(path):
    text = Path(path).read_text(errors="replace")
    start = text.index("DATA;") + len("DATA;")
    end = text.rindex("ENDSEC;")
    entities = {}
    for statement in split_statements(text[start:end]):
        statement = statement.strip()
        if not statement.startswith("#"):
            continue
        eq = statement.index("=")
        entities[int(statement[1:eq])] = parse_entity(statement[eq + 1:])
    return entities


class Model:
    def __init__(self, path):
        self.e = load_entities(path)
        self.by_type = defaultdict(list)
        for eid, types in self.e.items():
            for name in types:
                self.by_type[name].append(eid)
        self.warnings = []
        self._index()
        self._geometry_cache = {}

    def _args(self, eid, name):
        return self.e[eid][name]

    def _index(self):
        product_names = {}
        for eid in self.by_type["PRODUCT"]:
            args = self._args(eid, "PRODUCT")
            product_names[eid] = args[1] or args[0]

        formation_to_product = {}
        for name in ("PRODUCT_DEFINITION_FORMATION",
                     "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"):
            for eid in self.by_type[name]:
                formation_to_product[eid] = self._args(eid, name)[2]

        self.pd_name = {}
        for eid in self.by_type["PRODUCT_DEFINITION"]:
            formation = self._args(eid, "PRODUCT_DEFINITION")[2]
            self.pd_name[eid] = product_names.get(formation_to_product.get(formation), f"#{eid}")

        # A PRODUCT_DEFINITION_SHAPE points at a part or at an assembly occurrence.
        self.pds_of = {}
        for eid in self.by_type["PRODUCT_DEFINITION_SHAPE"]:
            definition = self._args(eid, "PRODUCT_DEFINITION_SHAPE")[2]
            self.pds_of[definition] = eid

        self.rep_of_pd = {}
        pds_to_rep = {}
        for eid in self.by_type["SHAPE_DEFINITION_REPRESENTATION"]:
            pds, rep = self._args(eid, "SHAPE_DEFINITION_REPRESENTATION")[:2]
            pds_to_rep[pds] = rep
        for pd in self.pd_name:
            pds = self.pds_of.get(pd)
            if pds in pds_to_rep:
                self.rep_of_pd[pd] = pds_to_rep[pds]

        # Links between a shape representation and its solid-geometry representation.
        self.rep_links = defaultdict(set)
        for eid in self.by_type["SHAPE_REPRESENTATION_RELATIONSHIP"]:
            types = self.e[eid]
            if "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION" in types:
                continue
            args = types["SHAPE_REPRESENTATION_RELATIONSHIP"]
            if len(args) < 4:
                args = types.get("REPRESENTATION_RELATIONSHIP", args)
            if len(args) >= 4:
                self.rep_links[args[2]].add(args[3])
                self.rep_links[args[3]].add(args[2])

        pds_to_rel = {}
        for eid in self.by_type["CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"]:
            rel, pds = self._args(eid, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")[:2]
            pds_to_rel[pds] = rel

        self.children = defaultdict(list)
        child_pds = set()
        for eid in self.by_type["NEXT_ASSEMBLY_USAGE_OCCURRENCE"]:
            args = self._args(eid, "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
            parent, child = args[3], args[4]
            child_pds.add(child)
            rel = pds_to_rel.get(self.pds_of.get(eid))
            transform = self._relationship_transform(rel, child)
            self.children[parent].append((args[0] or args[1] or self.pd_name[child], child, transform))

        self.roots = [pd for pd in self.pd_name if pd not in child_pds]

    def _placement(self, eid):
        args = self._args(eid, "AXIS2_PLACEMENT_3D")
        location = np.array(self._args(args[1], "CARTESIAN_POINT")[1], float)
        z = np.array(self._args(args[2], "DIRECTION")[1], float) if args[2] else np.array([0.0, 0, 1])
        z /= np.linalg.norm(z)
        x = np.array(self._args(args[3], "DIRECTION")[1], float) if args[3] else np.array([1.0, 0, 0])
        if abs(x @ z) > 0.999999:  # The reference direction is parallel to z.
            x = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0.0, 1, 0])
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, location
        return T

    def _relationship_transform(self, rel, child_pd):
        """Return the 4x4 transform from child coordinates to parent coordinates."""
        if rel is None:
            self.warnings.append(f"no transform for {self.pd_name[child_pd]}; used identity")
            return np.eye(4)
        types = self.e[rel]
        idt = types["REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"][0]
        rep_1, rep_2 = types["REPRESENTATION_RELATIONSHIP"][2:4]
        _, _, item_1, item_2 = self._args(idt, "ITEM_DEFINED_TRANSFORMATION")
        T1, T2 = self._placement(item_1), self._placement(item_2)
        child_rep = self.rep_of_pd.get(child_pd)
        if rep_1 == child_rep:
            return T2 @ np.linalg.inv(T1)
        if rep_2 == child_rep:
            return T1 @ np.linalg.inv(T2)
        self.warnings.append(f"cannot tell transform direction for {self.pd_name[child_pd]}")
        return T2 @ np.linalg.inv(T1)

    def _geometry(self, pd):
        """Return (cylinders, vertices) for one part in its own coordinates.

        Each cylinder is a (radius, unit axis, point on the axis) tuple, with
        identical cylinders merged.
        """
        if pd in self._geometry_cache:
            return self._geometry_cache[pd]

        stack = [self.rep_of_pd[pd]] if pd in self.rep_of_pd else []
        seen_reps, items = set(), []
        while stack:
            rep = stack.pop()
            if rep in seen_reps:
                continue
            seen_reps.add(rep)
            for args in self.e[rep].values():
                if len(args) >= 2 and isinstance(args[1], list):
                    items.extend(x for x in args[1] if isinstance(x, Ref))
            stack.extend(self.rep_links.get(rep, ()))

        cylinders, vertices, seen, stack = {}, [], set(), list(items)
        while stack:
            eid = stack.pop()
            if eid in seen:
                continue
            seen.add(eid)
            types = self.e[eid]
            if "CYLINDRICAL_SURFACE" in types:
                _, placement, radius = types["CYLINDRICAL_SURFACE"]
                T = self._placement(placement)
                axis = canonical_direction(T[:3, 2])
                point = closest_to_origin(T[:3, 3], axis)
                key = (round(radius, 4), *np.round(axis, 5), *np.round(point, 3))
                cylinders.setdefault(key, (radius, axis, point))
            if "VERTEX_POINT" in types:
                point_id = types["VERTEX_POINT"][1]
                vertices.append(self._args(point_id, "CARTESIAN_POINT")[1])
                continue
            if "AXIS2_PLACEMENT_3D" in types or "CARTESIAN_POINT" in types or "DIRECTION" in types:
                continue
            for args in types.values():
                push_refs(args, stack)

        result = (list(cylinders.values()), np.array(vertices, float).reshape(-1, 3))
        self._geometry_cache[pd] = result
        return result

    def instances(self):
        """Yield one record per part instance, in assembly coordinates."""
        records = []

        def walk(pd, T, path, depth, occurrence=None):
            name = self.pd_name[pd]
            label = occurrence or name
            full_path = f"{path}/{label}" if path else label
            # Identical occurrence names under one parent would give ambiguous paths.
            seen_paths[full_path] += 1
            if seen_paths[full_path] > 1:
                full_path = f"{full_path}#{seen_paths[full_path]}"
            kids = self.children.get(pd, [])
            record = {"path": full_path, "name": name, "depth": depth, "T": T, "is_part": not kids}
            cylinders, vertices = self._geometry(pd)
            if len(cylinders) or len(vertices):
                R, t = T[:3, :3], T[:3, 3]
                world_vertices = vertices @ R.T + t
                record["bbox_min"] = world_vertices.min(axis=0) if len(vertices) else None
                record["bbox_max"] = world_vertices.max(axis=0) if len(vertices) else None
                world_cylinders = []
                for radius, axis, point in cylinders:
                    world_axis = canonical_direction(R @ axis)
                    world_point = closest_to_origin(R @ point + t, world_axis)
                    world_cylinders.append({"radius": radius, "axis": world_axis, "point": world_point})
                world_cylinders.sort(key=lambda c: (-c["radius"], *c["point"]))
                record["cylinders"] = world_cylinders
            else:
                record["cylinders"] = []
                record["bbox_min"] = record["bbox_max"] = None
            records.append(record)
            for child_occurrence, child, transform in kids:
                walk(child, T @ transform, full_path, depth + 1, child_occurrence)

        seen_paths = defaultdict(int)
        for root in self.roots:
            walk(root, np.eye(4), "", 0)
        return records


def push_refs(value, stack):
    if isinstance(value, Ref):
        stack.append(int(value))
    elif isinstance(value, list):
        for item in value:
            push_refs(item, stack)


def canonical_direction(v):
    """Pick one sign for a line's direction, so equal lines compare equal."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    for component in v:
        if abs(component) > 1e-9:
            return v if component > 0 else -v
    return v


def closest_to_origin(point, axis):
    return point - (point @ axis) * axis


def line_relation(c1, c2):
    """Return the angle in degrees, shortest distance, and endpoints for two lines."""
    u, v = c1["axis"], c2["axis"]
    p, q = c1["point"], c2["point"]
    angle = np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1)))
    w = p - q
    a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
    denominator = a * c - b * b
    if denominator < 1e-10:  # Parallel lines have no unique closest points.
        s, t = 0.0, e / c
    else:
        s = (b * e - c * d) / denominator
        t = (a * e - b * d) / denominator
    a_point, b_point = p + s * u, q + t * v
    return angle, float(np.linalg.norm(a_point - b_point)), a_point, b_point


def fmt(v, digits=3):
    return "(" + ", ".join(f"{x:.{digits}f}" for x in v) + ")"


def pick_one(records, pattern):
    matches = [r for r in records if r["cylinders"] and re.search(pattern, r["path"])]
    if len(matches) != 1:
        lines = "\n  ".join(r["path"] for r in matches[:15]) or "(none)"
        sys.exit(f"--between: {pattern!r} must match 1 part, but matched {len(matches)}:\n  {lines}")
    return matches[0]


def print_cylinders(record, min_radius):
    print(f"\n{record['path']}")
    if record["bbox_min"] is not None:
        print(f"  bbox min {fmt(record['bbox_min'])}  max {fmt(record['bbox_max'])}")
    for index, cylinder in enumerate(record["cylinders"]):
        if cylinder["radius"] >= min_radius:
            print(f"  [{index:3d}] r={cylinder['radius']:8.3f}  axis={fmt(cylinder['axis'], 4)}"
                  f"  through={fmt(cylinder['point'])}")


def main():
    parser = argparse.ArgumentParser(description="Read assembly geometry from a STEP file.")
    parser.add_argument("file")
    parser.add_argument("--tree", action="store_true", help="print the assembly hierarchy")
    parser.add_argument("--part", help="print cylinders for parts whose path matches this regex")
    parser.add_argument("--min-radius", type=float, default=0.0, help="hide smaller cylinders (mm)")
    parser.add_argument("--between", nargs=4, metavar=("A", "I", "B", "J"),
                        help="relate cylinder I of part A to cylinder J of part B")
    parser.add_argument("--json", help="write every instance to this JSON file")
    args = parser.parse_args()

    model = Model(args.file)
    records = model.instances()

    if args.tree:
        for record in records:
            print("  " * record["depth"] + record["name"])
    elif args.part:
        matches = [r for r in records if re.search(args.part, r["path"])]
        if not matches:
            sys.exit(f"no part path matches {args.part!r}")
        for record in matches:
            print_cylinders(record, args.min_radius)
    elif args.between:
        a, b = pick_one(records, args.between[0]), pick_one(records, args.between[2])
        c1 = a["cylinders"][int(args.between[1])]
        c2 = b["cylinders"][int(args.between[3])]
        angle, distance, p1, p2 = line_relation(c1, c2)
        print(f"A: {a['path']} [{args.between[1]}] r={c1['radius']:.3f} axis={fmt(c1['axis'], 4)}")
        print(f"B: {b['path']} [{args.between[3]}] r={c2['radius']:.3f} axis={fmt(c2['axis'], 4)}")
        print(f"angle between axes: {angle:.3f} deg")
        if angle < NEARLY_PARALLEL_DEG:
            # Closest points of nearly parallel lines can be meters from the arm,
            # so measure where the axes actually pass near part A.
            center = (a["bbox_min"] + a["bbox_max"]) / 2
            p1 = c1["point"] + ((center - c1["point"]) @ c1["axis"]) * c1["axis"]
            p2 = c2["point"] + ((p1 - c2["point"]) @ c2["axis"]) * c2["axis"]
            print(f"nearly parallel: distance measured at part A = {np.linalg.norm(p1 - p2):.3f} mm")
            print(f"points used: {fmt(p1)} and {fmt(p2)}")
        else:
            print(f"shortest distance:  {distance:.3f} mm")
            print(f"closest points: {fmt(p1)} and {fmt(p2)}")
    else:
        parts = [r for r in records if r["is_part"]]
        all_min = [r["bbox_min"] for r in records if r["bbox_min"] is not None]
        all_max = [r["bbox_max"] for r in records if r["bbox_max"] is not None]
        print(f"entities: {len(model.e)}  instances: {len(records)}  parts: {len(parts)}")
        if all_min:
            print(f"assembly bbox (mm): {fmt(np.min(all_min, axis=0))} to {fmt(np.max(all_max, axis=0))}")
        print()
        for record in records:
            if record["cylinders"] or record["bbox_min"] is not None:
                size = fmt(record["bbox_max"] - record["bbox_min"], 1) if record["bbox_min"] is not None else "-"
                print(f"{len(record['cylinders']):4d} cyl  size {size:28s}  {record['path']}")

    if args.json:
        def clean(record):
            out = {k: record[k] for k in ("path", "name", "depth", "is_part")}
            out["transform"] = record["T"].tolist()
            for key in ("bbox_min", "bbox_max"):
                out[key] = None if record[key] is None else record[key].tolist()
            out["cylinders"] = [{"radius": c["radius"], "axis": c["axis"].tolist(), "point": c["point"].tolist()}
                                for c in record["cylinders"]]
            return out
        Path(args.json).write_text(json.dumps([clean(r) for r in records], indent=1))
        print(f"wrote {args.json}")

    for warning in sorted(set(model.warnings)):
        print(f"warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
