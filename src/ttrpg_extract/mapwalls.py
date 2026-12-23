"""A map printed on a square grid, made into walls for a virtual tabletop (D160).

The walls are traced by the tracer of the owner's Foundry module
(`wall-trace.mjs` of foundryvtt-acks-extras), run through Node from where it
stands. This module finds what that tracer must be told and until now a person
measured: the drawn grid, and the mode and gray threshold.

- `find_grid`: the square lattice whose lines meet the most drawn edges, one
  pitch for both ways, since a multiple of the true pitch is easily taken when
  each is found alone.
- `offers`: every mode is traced over a range of thresholds with no
  correction, and each mode offers the middle of its longest run of thresholds
  whose walls stay the same. A person picks one from the overlays; no code
  picks. Scored on the module's finished maps, walls that held still over
  every threshold were as often wrong as right (D160), so the length of a run
  is printed and decides nothing between modes.

What is written for a map:
- the recipe: page, crop, grid, mode, threshold and a person's corrections, in
  the shape of the module's scene rows, with a coarse print of the picture
  (`image_print`) so it is refused on another picture. It holds no wall;
- the walls, resolved, in page points: a master reference in the form the
  module's `wall-compare.mjs` reads as a key, never for the module to ship;
- a Universal VTT file (`uvtt`), which holds the map's picture;
- an overlay of the walls and the grid on the map for each offer, and for the
  one picked, for a person to check.
All of it is made from the book and stays under the data directory.

Not read here: hex grids, plans of several storeys, lights, and the feet a
square stands for, which a person states.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

TRACER_ENV = "TTRPG_EXTRACT_WALL_TRACER"
SHIM = Path(__file__).with_name("walltrace.mjs")
TRACE_PITCH = 50
"""Pixels to a drawn square in the render the tracer reads: its own `TRACE_PITCH`."""
MAX_PIXELS = 16_000_000
"""The largest render the tracer takes."""
MODES = ("grid", "stroke", "contour", "hatch")
"""The tracer's modes, in the order a tie between them is settled: the lattice's own walls first."""
THRESHOLDS = tuple(range(60, 201, 10))
SAME = 0.97
"""Two traces are the same walls when each covers this share of the other."""
NEAR = 0.25
"""How far, in squares, a wall may stand from another and be the same wall."""
CELLS_MIN = 5
"""A lattice of fewer squares than this each way is not looked for."""
PRINT_SIDE = 16
PRINT_APART = 40
"""Bits of 256 by which two prints may differ and be of one picture."""

Box = tuple[float, float, float, float]


class MapWallsError(ValueError):
    """A map cannot be traced, and why; no word of the book is in it."""


@dataclass(frozen=True)
class Grid:
    """A square lattice in page points: a square's width and height, and one crossing of its lines."""

    px: float
    py: float
    x0: float
    y0: float

    def block(self) -> dict:
        return {"family": "square", "box": {"w": round(self.px, 4), "h": round(self.py, 4)}, "centre": [round(self.x0 + self.px / 2, 3), round(self.y0 + self.py / 2, 3)]}

    @classmethod
    def of(cls, block: Mapping) -> Grid:
        if block.get("family") != "square":
            raise MapWallsError("only a square grid is traced")
        try:
            w, h = float(block["box"]["w"]), float(block["box"]["h"])
            cx, cy = (float(v) for v in block["centre"])
        except (KeyError, TypeError, ValueError):
            raise MapWallsError("the recipe's grid needs box {w, h} and centre [x, y], in page points") from None
        if not (w > 0 and h > 0):
            raise MapWallsError("the recipe's grid has no size")
        return cls(w, h, cx - w / 2, cy - h / 2)


@dataclass(frozen=True)
class Offer:
    """One mode's try: its trace, and how many thresholds in a row gave the same walls."""

    trace: dict
    run: int

    @property
    def mode(self) -> str:
        return self.trace["mode"]


# -- the grid ------------------------------------------------------------


def _edges(gray, axis: int):
    """How much the gray changes across each pixel line, one figure a line; a
    single strong edge counts no more than a drawn line does."""
    import numpy as np

    g = np.asarray(gray, dtype=np.int16)
    line = np.minimum(np.abs(np.diff(g, axis=axis)), 40).sum(axis=1 - axis).astype(np.float64)
    spread = line.std()
    return (line - line.mean()) / spread if spread > 0 else line * 0


def _comb(line, pitch: float):
    """(score, offset) of the lattice of this pitch that meets the most edges.
    The mean over its lines, weighed by their number, so a multiple of the
    pitch scores less than the pitch."""
    import numpy as np

    lines = int((len(line) - 1) // pitch)
    offsets = np.arange(0, pitch, 0.5)
    at = offsets[:, None] + pitch * np.arange(lines)[None]
    scores = np.interp(at, np.arange(len(line)), line).mean(axis=1) * math.sqrt(lines)
    k = int(scores.argmax())
    return float(scores[k]), float(offsets[k])


def find_grid(gray, scale: float, crop: Box) -> Grid:
    """The square lattice drawn in a render of `crop` at `scale` pixels to the
    point. Always an answer: whether it is the grid is a person's to confirm."""
    import numpy as np

    across, down = _edges(gray, 1), _edges(gray, 0)
    most = min(len(across), len(down)) / CELLS_MIN
    least = max(4 * scale, 8.0)
    if most <= least:
        raise MapWallsError("the map is too small to find a grid in")

    def best(line, pitches):
        return max((*_comb(line, p), p) for p in pitches)

    coarse = max(np.arange(least, most, 0.1), key=lambda p: _comb(across, p)[0] + _comb(down, p)[0])
    near = np.arange(coarse * 0.985, coarse * 1.015, 0.02)
    (_, ox, px), (_, oy, py) = best(across, near), best(down, near)
    # Line k of the figures is the change between pixels k and k+1.
    return Grid(px / scale, py / scale, crop[0] + (ox + 1) / scale, crop[1] + (oy + 1) / scale)


# -- the tracer ----------------------------------------------------------


def tracer_path(given: str | os.PathLike[str] | None = None) -> Path:
    """The tracer's file: the file given, or the module's folder it is in, or
    the same named by `TTRPG_EXTRACT_WALL_TRACER`."""
    raw = given or os.environ.get(TRACER_ENV)
    if not raw:
        raise MapWallsError(f"no wall tracer: pass --tracer or set {TRACER_ENV} to a checkout of foundryvtt-acks-extras")
    path = Path(raw).expanduser()
    if path.is_dir():
        path = path / "scripts" / "importer" / "wall-trace.mjs"
    if not path.is_file():
        raise MapWallsError("the wall tracer is not where --tracer says (scripts/importer/wall-trace.mjs)")
    return path


def _ask(tracer: Path, gray, extraction: Mapping, scale: float, settings: Sequence[Mapping] | None) -> dict:
    head = {"width": gray.shape[1], "height": gray.shape[0], "scale": scale, "extraction": extraction, "settings": settings}
    try:
        done = subprocess.run(["node", str(SHIM), str(tracer)], input=json.dumps(head).encode() + b"\n" + gray.tobytes(), capture_output=True, timeout=900)
    except FileNotFoundError:
        raise MapWallsError("Node is not installed, and the wall tracer runs on it") from None
    except subprocess.TimeoutExpired:
        raise MapWallsError("the wall tracer took more than 15 minutes") from None
    if done.returncode:
        raise MapWallsError("the wall tracer stopped: " + (done.stderr.decode("utf-8", "replace").strip().splitlines() or ["no reason given"])[-1][:120])
    return json.loads(done.stdout)


def trace(tracer: Path, gray, extraction: Mapping, scale: float) -> dict:
    """The walls of an extraction whose settings are stated, corrections and all."""
    made = _ask(tracer, gray, extraction, scale, None)
    one = made["traces"][0]
    if "error" in one:
        raise MapWallsError(f"the tracer refused the recipe: {one['error']}")
    return {**one, "version": made["version"]}


# -- comparing walls -----------------------------------------------------


def _points(walls: Sequence[Mapping], grid: Grid):
    """Points along the walls, a tenth of a square apart, in squares."""
    import numpy as np

    if not walls:
        return np.zeros((0, 2))
    c = np.array([w["c"] for w in walls], dtype=np.float64).reshape(-1, 2, 2)
    c = (c - [grid.x0, grid.y0]) / [grid.px, grid.py]
    n = np.maximum(1, np.ceil(np.hypot(*(c[:, 1] - c[:, 0]).T) / 0.1)).astype(int)
    which = np.repeat(np.arange(len(c)), n)
    step = (np.concatenate([np.arange(k) for k in n]) + 0.5) / n[which]
    return c[which, 0] + (c[which, 1] - c[which, 0]) * step[:, None]


def cover(a: Sequence[Mapping], b: Sequence[Mapping], grid: Grid) -> float:
    """The share of the length of walls `a` that has a wall of `b` within `NEAR` squares, whatever its kind."""
    import numpy as np

    pa, pb = _points(a, grid), _points(b, grid)
    if not len(pa) or not len(pb):
        return 0.0
    fine = 0.05
    low = np.minimum(pa.min(axis=0), pb.min(axis=0)) - 1
    size = np.ceil((np.maximum(pa.max(axis=0), pb.max(axis=0)) + 1 - low) / fine).astype(int) + 1
    near = np.zeros(size, dtype=bool)
    at = np.unique(np.round((pb - low) / fine).astype(int), axis=0)
    reach = round(NEAR / fine)
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if dx * dx + dy * dy <= reach * reach:
                near[at[:, 0] + dx, at[:, 1] + dy] = True
    mine = np.round((pa - low) / fine).astype(int)
    return float(near[mine[:, 0], mine[:, 1]].mean())


def same_walls(a: Sequence[Mapping], b: Sequence[Mapping], grid: Grid) -> bool:
    return bool(a) and bool(b) and min(cover(a, b, grid), cover(b, a, grid)) >= SAME


def rooms(walls: Sequence[Mapping], grid: Grid, crop: Box):
    """(a label a tenth of a square, how many labels): the spaces the walls
    shut in with every door closed. 0 is a wall; 1 is what reaches the crop's edge."""
    import numpy as np
    from PIL import Image, ImageDraw

    tenth = (grid.px / 10, grid.py / 10)
    w, h = math.ceil((crop[2] - crop[0]) / tenth[0]) + 2, math.ceil((crop[3] - crop[1]) / tenth[1]) + 2
    plan = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(plan)
    for wall in walls:
        x0, y0, x1, y1 = wall["c"]
        draw.line([(x0 - crop[0]) / tenth[0] + 1, (y0 - crop[1]) / tenth[1] + 1, (x1 - crop[0]) / tenth[0] + 1, (y1 - crop[1]) / tenth[1] + 1], fill=-1)
    label = np.array(plan).ravel().tolist()
    # The rim outside the crop is open, so what leaks off the map joins it.
    for i in (*range(w), *range(w * (h - 1), w * h), *range(0, w * h, w), *range(w - 1, w * h, w)):
        label[i] = 0
    count = 0
    for start in range(w * h):
        if label[start]:
            continue
        count += 1
        label[start] = count
        stack = [start]
        while stack:
            i = stack.pop()
            x = i % w
            for j in (i - w, i + w, i - 1 if x else -1, i + 1 if x < w - 1 else -1):
                if 0 <= j < w * h and label[j] == 0:
                    label[j] = count
                    stack.append(j)
    out = np.array(label).reshape(h, w)
    return np.where(out < 0, 0, out), count


def rooms_met(key: Sequence[Mapping], made: Sequence[Mapping], grid: Grid, crop: Box) -> tuple[int, int]:
    """(rooms of `key` that `made` shuts in alike, rooms of `key`). A room is
    a space of a square or more that does not reach the crop's edge; it is met
    by a space that shares nine tenths of the two together."""
    import numpy as np

    ours, _ = rooms(made, grid, crop)
    theirs, n = rooms(key, grid, crop)
    sizes, mine = np.bincount(theirs.ravel(), minlength=n + 1), np.bincount(ours.ravel())
    met = total = 0
    for k in range(2, n + 1):
        if sizes[k] < 81:  # a square, less its walls
            continue
        total += 1
        shared = np.bincount(ours[theirs == k])
        shared[:2] = 0
        j = int(shared.argmax()) if len(shared) else 0
        met += bool(j > 1 and shared[j] >= 0.9 * (sizes[k] + mine[j] - shared[j]))
    return met, total


def doors_met(key: Sequence[Mapping], made: Sequence[Mapping], grid: Grid) -> tuple[int, int, int]:
    """(doors of `key` matched, doors of `key`, doors of `made` that match none), one to one within six tenths of a square."""
    def middles(walls):
        return [((c[0] + c[2]) / 2 / grid.px, (c[1] + c[3]) / 2 / grid.py) for c in (w["c"] for w in walls if w.get("door"))]

    left, wanted, hit = middles(made), middles(key), 0
    for at in wanted:
        k = min(range(len(left)), key=lambda i: math.dist(at, left[i]), default=None)
        if k is not None and math.dist(at, left[k]) <= 0.6:
            left.pop(k)
            hit += 1
    return hit, len(wanted), len(left)


# -- the offers ----------------------------------------------------------


def sweep(tracer: Path, gray, extraction: Mapping, scale: float) -> dict[str, list[dict]]:
    """Every mode's traces over THRESHOLDS, with no correction; one the tracer refused holds `error`."""
    with ThreadPoolExecutor(max_workers=min(len(MODES), os.cpu_count() or 1)) as pool:
        made = list(pool.map(lambda mode: _ask(tracer, gray, {**extraction, "walls": {"corrections": []}}, scale, [{"mode": mode, "threshold": t} for t in THRESHOLDS]), MODES))
    swept = {mode: [{**t, "version": answer["version"]} for t in answer["traces"]] for mode, answer in zip(MODES, made)}
    if all("error" in t for traces in swept.values() for t in traces):
        raise MapWallsError(f"the tracer refused every setting: {swept[MODES[0]][0]['error']}")
    return swept


def offers(swept: Mapping[str, Sequence[Mapping]], grid: Grid) -> list[Offer]:
    """One offer a mode that draws a wall, in the order of MODES."""
    out = []
    for traces in swept.values():
        best: list = []
        run: list = []
        for t in traces:
            if not t.get("walls"):
                run = []
                continue
            run = [*run, t] if run and same_walls(run[-1]["walls"], t["walls"], grid) else [t]
            best = max(best, run, key=len)
        if best:
            out.append(Offer(dict(best[len(best) // 2]), len(best)))
    return out


# -- what is written -----------------------------------------------------


def image_print(gray) -> str:
    """A coarse print of a picture, 256 bits: which sixteenths each way are
    lighter than the middle one. Enough to refuse another picture; no wall can
    be read off it."""
    import numpy as np
    from PIL import Image

    small = np.asarray(Image.fromarray(gray).resize((PRINT_SIDE, PRINT_SIDE), Image.Resampling.BOX), dtype=np.float64)
    return np.packbits(small.ravel() > np.median(small)).tobytes().hex()


def print_apart(a: str, b: str) -> int:
    """Bits by which two prints differ; every bit when one is no print."""
    try:
        x, y = bytes.fromhex(a), bytes.fromhex(b)
    except ValueError:
        return PRINT_SIDE**2
    return (int.from_bytes(x) ^ int.from_bytes(y)).bit_count() if len(x) == len(y) == PRINT_SIDE**2 // 8 else PRINT_SIDE**2


def frame(grid: Grid, crop: Box) -> tuple[Box, int, int]:
    """(box, columns, rows): the whole squares that hold the crop. A tabletop's grid starts at its picture's corner."""
    c0, r0 = math.floor((crop[0] - grid.x0) / grid.px + 1e-6), math.floor((crop[1] - grid.y0) / grid.py + 1e-6)
    c1, r1 = math.ceil((crop[2] - grid.x0) / grid.px - 1e-6), math.ceil((crop[3] - grid.y0) / grid.py - 1e-6)
    return (grid.x0 + c0 * grid.px, grid.y0 + r0 * grid.py, grid.x0 + c1 * grid.px, grid.y0 + r1 * grid.py), c1 - c0, r1 - r0


def on_squares(image, crop: Box, grid: Grid, square: int):
    """The crop's picture set on whole squares of `square` pixels, white where the squares pass the crop."""
    from PIL import Image

    box, cols, rows = frame(grid, crop)
    sx, sy = square / grid.px, square / grid.py
    sheet = Image.new("RGB", (cols * square, rows * square), (255, 255, 255))
    size = (max(1, round((crop[2] - crop[0]) * sx)), max(1, round((crop[3] - crop[1]) * sy)))
    sheet.paste(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), (round((crop[0] - box[0]) * sx), round((crop[1] - box[1]) * sy)))
    return sheet


def uvtt(walls: Sequence[Mapping], grid: Grid, crop: Box, sheet, square: int) -> dict:
    """The Universal VTT document (format 0.3), positions in squares. A door
    is a closed portal, and a wall that sight passes an open one, which
    importers read as a window. A secret door has no form there and is a plain
    wall; a wall seen over (`terrain`) goes with the objects."""
    box, cols, rows = frame(grid, crop)

    def at(x: float, y: float) -> dict:
        return {"x": round((x - box[0]) / grid.px, 4), "y": round((y - box[1]) / grid.py, 4)}

    lines, objects, portals = [], [], []
    for w in walls:
        a, b = at(*w["c"][:2]), at(*w["c"][2:])
        if w.get("door") == 1 or w.get("invisible"):
            portals.append({
                "position": {"x": round((a["x"] + b["x"]) / 2, 4), "y": round((a["y"] + b["y"]) / 2, 4)}, "bounds": [a, b],
                "rotation": round(math.atan2(b["y"] - a["y"], b["x"] - a["x"]), 6), "closed": w.get("door") == 1, "freestanding": False,
            })
        else:
            (objects if w.get("terrain") else lines).append([a, b])
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return {
        "format": 0.3,
        "resolution": {"map_origin": {"x": 0, "y": 0}, "map_size": {"x": cols, "y": rows}, "pixels_per_grid": square},
        "line_of_sight": lines, "objects_line_of_sight": objects, "portals": portals,
        "environment": {"baked_lighting": False, "ambient_light": "ffffffff"}, "lights": [],
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


def overlay(walls: Sequence[Mapping], grid: Grid, crop: Box, sheet, square: int):
    """The map paled, the grid as found in cyan, walls red, doors blue, secret doors purple, walls sight passes green."""
    from PIL import Image, ImageDraw

    shown = Image.blend(sheet, Image.new("RGB", sheet.size, (255, 255, 255)), 0.45)
    draw = ImageDraw.Draw(shown)
    for x in range(0, sheet.width + 1, square):
        draw.line([x, 0, x, sheet.height], fill=(0, 190, 210))
    for y in range(0, sheet.height + 1, square):
        draw.line([0, y, sheet.width, y], fill=(0, 190, 210))
    box, _, _ = frame(grid, crop)
    for w in walls:
        colour = {1: (20, 70, 230), 2: (150, 30, 190)}.get(w.get("door") or 0, (20, 140, 60) if w.get("invisible") or w.get("terrain") else (220, 20, 20))
        c = w["c"]
        draw.line([(c[0] - box[0]) / grid.px * square, (c[1] - box[1]) / grid.py * square, (c[2] - box[0]) / grid.px * square, (c[3] - box[1]) / grid.py * square], fill=colour, width=max(2, square // 12))
    return shown


def counts(walls: Sequence[Mapping]) -> dict[str, int]:
    doors = sum(w.get("door") == 1 for w in walls)
    secret = sum(w.get("door") == 2 for w in walls)
    passed = sum(bool(w.get("invisible") or w.get("terrain")) for w in walls)
    return {"walls": len(walls) - doors - secret - passed, "doors": doors, "secret_doors": secret, "seen_through": passed}


# -- the render ----------------------------------------------------------


def gray_of(image):
    import numpy as np

    return np.asarray(image.convert("L"), dtype=np.uint8)


def pixels_ok(box: Box, scale: float) -> None:
    """Refuse a render the tracer would not take, before it is drawn."""
    if (box[2] - box[0]) * (box[3] - box[1]) * scale * scale > MAX_PIXELS:
        raise MapWallsError("the map is too large to trace at the tracer's size; is the grid right?")


# -- one map, end to end -------------------------------------------------

LOOK = 200 / 72
"""Pixels to the point of the render the grid is looked for in."""


def crop_block(box: Box) -> dict[str, float]:
    return {"x": round(box[0], 3), "y": round(box[1], 3), "w": round(box[2] - box[0], 3), "h": round(box[3] - box[1], 3)}


def crop_of(block: Mapping) -> Box:
    try:
        x, y, w, h = (float(block[k]) for k in "xywh")
    except (KeyError, TypeError, ValueError):
        raise MapWallsError("the recipe's crop needs x, y, w and h, in page points") from None
    if not (w > 0 and h > 0):
        raise MapWallsError("the recipe's crop has no size")
    return x, y, x + w, y + h


def _drawn(draw, crop: Box, grid: Grid, page: int):
    """(gray, extraction, scale): the render the tracer reads and what it is told of it."""
    scale = TRACE_PITCH / grid.px
    pixels_ok(crop, scale)
    image, held = draw(crop, scale)
    return gray_of(image), {"page": page, "crop": crop_block(held), "grid": grid.block()}, scale


def _grid_of(draw, crop: Box, given: Mapping) -> Grid:
    if given.get("grid"):
        return Grid.of(given["grid"])
    image, held = draw(crop, LOOK)
    return find_grid(gray_of(image), LOOK, held)


def read_map(draw, tracer: Path, page: int, crop: Box, recipe: Mapping | None = None) -> tuple[dict, dict | None, list[Offer]]:
    """(recipe, trace or None, offers) for a map. `draw(box, scale)` gives a
    render and the box it holds. What `recipe` states is kept (its grid, its
    walls block with a person's corrections, its feet to a square); its picture
    must be the one it was made from. With a walls block the map is traced by
    it; without one there is no trace, only the offers to pick from, whose
    thresholds the recipe keeps under `offers`."""
    given = dict(recipe or {})
    grid = _grid_of(draw, crop, given)
    gray, extraction, scale = _drawn(draw, crop, grid, page)
    seen = image_print(gray)
    if given.get("image") and print_apart(given["image"], seen) > PRINT_APART:
        raise MapWallsError("the picture is not the one the recipe was made from")
    out = {**given, "page": page, "crop": crop_block(crop), "grid": {**(given.get("grid") or {}), **grid.block()}, "image": given.get("image") or seen}
    if given.get("walls"):
        made = trace(tracer, gray, {**extraction, "walls": given["walls"]}, scale)
        out["tracer"] = made["version"]
        return out, made, []
    found = offers(sweep(tracer, gray, extraction, scale), grid)
    if not found:
        raise MapWallsError("no setting draws a wall")
    out |= {"tracer": found[0].trace["version"], "offers": {o.mode: o.trace["threshold"] for o in found}}
    return out, None, found


def picked(recipe: Mapping, pick: str) -> dict:
    """The recipe with its walls by one mode, `stroke` at the threshold offered
    or `stroke@120`; a person's corrections are kept."""
    mode, _, threshold = pick.partition("@")
    if mode not in MODES:
        raise MapWallsError(f"no such mode; the tracer's are {', '.join(MODES)}")
    if threshold:
        if not threshold.isdecimal() or not 0 < int(threshold) < 256:
            raise MapWallsError("a threshold is a gray from 1 to 255")
        gray = int(threshold)
    elif mode in (recipe.get("offers") or {}):
        gray = recipe["offers"][mode]
    else:
        raise MapWallsError(f"the recipe holds no offer of {mode}; state a threshold, {mode}@120")
    held = recipe.get("walls") or {}
    return {**recipe, "walls": {**held, "mode": mode, "threshold": gray, "corrections": held.get("corrections", [])}}


# -- scored against the module's finished recipes ------------------------


def finished(module: Path, books: Sequence[str]) -> list[dict]:
    """The module's scene rows that hold walls on a square grid, of these
    books; rows that make the same scene of the same drawing are one."""
    out = []
    seen = set()
    for book in books:
        for path in sorted((module / "register" / book).glob("*.json")):
            rows = json.loads(path.read_text(encoding="utf-8"))
            for row in rows if isinstance(rows, list) else rows.get("rows") or []:
                scene = row.get("scene") if isinstance(row, dict) else None
                if scene and scene.get("walls") and (scene.get("grid") or {}).get("family") == "square":
                    drawing = json.dumps([book, row["pages"][0], scene["crop"], scene["grid"], scene["walls"]], sort_keys=True)
                    if drawing not in seen:
                        seen.add(drawing)
                        out.append(row)
    return out


def _ground(scene: Mapping) -> dict:
    """A scene's walls block for its first storey: corrections placed in another storey's crop are left out."""
    walls = dict(scene["walls"])
    if scene.get("levels"):
        x0, y0, x1, y1 = crop_of(scene["crop"])

        def inside(k: Mapping) -> bool:
            flat = next((k[f][: 4 if f == "rect" else None] for f in ("line", "at", "paint", "along", "rect") if f in k), None)
            return flat is None or all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in zip(flat[::2], flat[1::2]))

        walls["corrections"] = [k for k in walls.get("corrections", []) if inside(k)]
    return walls


def score(row: Mapping, draw, tracer: Path) -> dict:
    """How near each offer comes to a finished recipe's walls: figures only.
    `own` is from the crop alone and `given_grid` on the recipe's grid. Two
    more, on that grid, say what limits the offers: `bare`, the recipe's own
    setting without its corrections, and `best`, the nearest of every setting
    swept."""
    scene = row["scene"]
    crop, right = crop_of(scene["crop"]), Grid.of(scene["grid"])
    gray, extraction, scale = _drawn(draw, crop, right, 0)
    key = trace(tracer, gray, {**extraction, "walls": _ground(scene)}, scale)["walls"]

    def near(traced: Mapping) -> dict:
        walls = traced["walls"]
        return {
            "threshold": traced["threshold"],
            "rooms": list(rooms_met(key, walls, right, crop)),
            "doors": list(doors_met(key, walls, right)),
            "found": round(cover(key, walls, right), 3),
            "right": round(cover(walls, key, right), 3),
        }

    def offered(swept, grid) -> dict:
        return {o.mode: {"run": o.run, **near(o.trace)} for o in offers(swept, grid)}

    walls = scene["walls"]
    out: dict = {"id": row["id"], "recipe": [walls["mode"], walls["threshold"], len(walls.get("corrections", []))]}
    try:
        grid = _grid_of(draw, crop, {})
        off = lambda a, b, p: abs((a - b + p / 2) % p - p / 2) / p  # noqa: E731
        out["grid"] = {"pitch": round(grid.px / right.px, 3), "offset": round(max(off(grid.x0, right.x0, right.px), off(grid.y0, right.y0, right.py)), 2)}
        own_gray, own_extraction, own_scale = _drawn(draw, crop, grid, 0)
        out["own"] = offered(sweep(tracer, own_gray, own_extraction, own_scale), grid)
    except MapWallsError as error:
        out["refused"] = str(error)
    swept = sweep(tracer, gray, extraction, scale)
    out["given_grid"] = offered(swept, right)
    drew = [t for traces in swept.values() for t in traces if t.get("walls")]
    if drew:
        best = max(drew, key=lambda t: cover(key, t["walls"], right) + cover(t["walls"], key, right))
        out["best"] = {"mode": best["mode"], **near(best)}
    out["bare"] = near(trace(tracer, gray, {**extraction, "walls": {**walls, "corrections": []}}, scale))
    return out
