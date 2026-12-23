"""Maps made into walls (D160): the drawn grid is found, every mode
that draws a wall is offered and none is picked by code, what is written says where every wall is, and a recipe is refused on another picture.
The maps are drawn here and the tracer is a stand-in written here, so neither
a book nor the module's checkout is needed; Node is."""

from __future__ import annotations

import base64
import io
import json
import shutil

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
from PIL import Image, ImageDraw  # noqa: E402

from ttrpg_extract import mapwalls  # noqa: E402
from ttrpg_extract.mapwalls import Grid, MapWallsError  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="the wall tracer runs on Node")

PITCH, X0, Y0, COLS, ROWS = 12.4, 7.0, 9.0, 20, 14  # page points
CROP = (0.0, 0.0, 2 * X0 + COLS * PITCH, 2 * Y0 + ROWS * PITCH)
ROOMS = ((2, 2, 6, 5), (10, 2, 17, 8), (2, 8, 7, 12))
HALLS = ((7, 4, 9, 4), (4, 6, 4, 7))
GRID = Grid(PITCH, PITCH, X0, Y0)

TRACER = """
// A stand-in for the module's tracer: a square is floor when its middle is light, and a wall stands between floor and not.
export const WALL_TRACE_VERSION = 7;
export function traceWalls(image, extraction, scale) {
  const { mode, threshold, corrections } = extraction.walls;
  if (mode !== "grid") throw new Error("only grid is drawn here");
  const { crop, grid } = extraction, p = grid.box.w, x0 = grid.centre[0] - p / 2, y0 = grid.centre[1] - p / 2;
  const floor = (i, j) => {
    const x = Math.round((x0 + (i + 0.3) * p - crop.x) * scale), y = Math.round((y0 + (j + 0.3) * p - crop.y) * scale);
    return x >= 0 && y >= 0 && x < image.width && y < image.height && image.gray[y * image.width + x] >= threshold;
  };
  const walls = [];
  for (let j = -1; j < 40; j++) for (let i = -1; i < 40; i++) {
    if (floor(i, j) !== floor(i + 1, j)) walls.push({ c: [x0 + (i + 1) * p, y0 + j * p, x0 + (i + 1) * p, y0 + (j + 1) * p], door: 0 });
    if (floor(i, j) !== floor(i, j + 1)) walls.push({ c: [x0 + i * p, y0 + (j + 1) * p, x0 + (i + 1) * p, y0 + (j + 1) * p], door: 0 });
  }
  for (const k of corrections ?? []) walls.push({ c: k.line, door: k.is === "door" ? 1 : k.is === "secret" ? 2 : 0 });
  return { walls, digest: {} };
}
"""


@pytest.fixture
def tracer(tmp_path):
    at = tmp_path / "module" / "scripts" / "importer"
    at.mkdir(parents=True)
    (at / "wall-trace.mjs").write_text(TRACER, encoding="utf-8")
    return mapwalls.tracer_path(tmp_path / "module")


def plan(texture: bool = False, rooms=ROOMS):
    """A map drawn at 6 pixels to the point: black rock, white squares with thin gray lines; or squares each of its own gray."""
    s = 6
    image = Image.new("RGB", (round(CROP[2] * s), round(CROP[3] * s)), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    shade = np.random.default_rng(3).integers(40, 230, (ROWS, COLS))
    cells = [(c, r) for c in range(COLS) for r in range(ROWS)] if texture else [(c, r) for a, b, d, e in (*rooms, *HALLS) for c in range(a, d + 1) for r in range(b, e + 1)]
    for c, r in cells:
        v = int(shade[r, c]) if texture else 250
        draw.rectangle([(X0 + c * PITCH) * s, (Y0 + r * PITCH) * s, (X0 + (c + 1) * PITCH) * s, (Y0 + (r + 1) * PITCH) * s], fill=(v, v, v), outline=(160, 160, 160))
    return drawer(image, s)


def drawer(image, s):
    def draw(box, scale):
        part = image.crop(tuple(round(v * s) for v in box))
        part = part.resize((round((box[2] - box[0]) * scale), round((box[3] - box[1]) * scale)), Image.Resampling.LANCZOS)
        return part, (box[0], box[1], box[0] + part.width / scale, box[1] + part.height / scale)

    return draw


def test_the_drawn_grid_is_found_and_not_a_multiple_of_it():
    image, held = plan()(CROP, mapwalls.LOOK)
    found = mapwalls.find_grid(mapwalls.gray_of(image), mapwalls.LOOK, held)
    assert found.px == pytest.approx(PITCH, rel=0.004) and found.py == pytest.approx(PITCH, rel=0.004)
    for at, line in ((found.x0, X0), (found.y0, Y0)):
        off = (at - line) / PITCH
        assert abs(off - round(off)) < 0.05
    with pytest.raises(MapWallsError):
        mapwalls.find_grid(mapwalls.gray_of(image)[:20, :20], mapwalls.LOOK, held)


@needs_node
def test_a_map_is_offered_and_walls_come_only_of_a_pick(tracer):
    recipe, made, found = mapwalls.read_map(plan(), tracer, 3, CROP)
    assert made is None and "walls" not in recipe, "no code picks a setting, however still its walls hold"
    assert [o.mode for o in found] == ["grid"], "a mode the tracer refused is not offered"
    assert found[0].run == len(mapwalls.THRESHOLDS) and recipe["offers"] == {"grid": found[0].trace["threshold"]}
    chosen, walled, none = mapwalls.read_map(plan(), tracer, 3, CROP, mapwalls.picked(recipe, "grid"))
    assert none == [] and chosen["page"] == 3 and chosen["tracer"] == 7
    assert chosen["walls"] == {"mode": "grid", "threshold": found[0].trace["threshold"], "corrections": []}
    assert mapwalls.same_walls(walled["walls"], found[0].trace["walls"], GRID)
    key = mapwalls.trace(tracer, mapwalls.gray_of(plan()(CROP, 50 / PITCH)[0]), {"page": 3, "crop": mapwalls.crop_block(CROP), "grid": GRID.block(), "walls": chosen["walls"]}, 50 / PITCH)["walls"]
    assert mapwalls.same_walls(walled["walls"], key, GRID)
    assert mapwalls.rooms_met(key, walled["walls"], GRID, CROP) == (1, 1), "with no door drawn, rooms and halls are one space"


@needs_node
def test_a_map_whose_walls_change_with_the_threshold_says_so(tracer):
    _, made, found = mapwalls.read_map(plan(texture=True), tracer, 1, CROP, {"grid": GRID.block()})
    assert made is None and found[0].run < 4


def test_a_pick_names_an_offer_or_states_its_threshold_and_keeps_corrections():
    recipe = {"offers": {"stroke": 110}, "walls": {"mode": "grid", "threshold": 90, "corrections": [{"is": "door"}]}}
    assert mapwalls.picked(recipe, "stroke")["walls"] == {"mode": "stroke", "threshold": 110, "corrections": [{"is": "door"}]}
    assert mapwalls.picked(recipe, "hatch@150")["walls"]["threshold"] == 150
    for wrong in ("hatch", "brush@90", "stroke@300", "stroke@x"):
        with pytest.raises(MapWallsError):
            mapwalls.picked(recipe, wrong)
    assert recipe["walls"]["mode"] == "grid", "the stored recipe is not changed in place"


@needs_node
def test_a_recipe_keeps_a_persons_corrections_and_is_refused_on_another_picture(tracer):
    offered, _, _ = mapwalls.read_map(plan(), tracer, 1, CROP)
    recipe, made, _ = mapwalls.read_map(plan(), tracer, 1, CROP, mapwalls.picked(offered, "grid"))
    door = [X0 + 7 * PITCH, Y0 + 4 * PITCH, X0 + 7 * PITCH, Y0 + 5 * PITCH]
    recipe["walls"]["corrections"] = [{"line": door, "is": "door"}]
    again, fixed, _ = mapwalls.read_map(plan(), tracer, 1, CROP, recipe)
    assert again["walls"] == recipe["walls"] and len(fixed["walls"]) == len(made["walls"]) + 1
    assert mapwalls.rooms_met(fixed["walls"], made["walls"], GRID, CROP) == (0, 2), "one missing door joins two rooms"
    assert mapwalls.doors_met(fixed["walls"], made["walls"], GRID) == (0, 1, 0)
    with pytest.raises(MapWallsError, match="not the one the recipe was made from"):
        mapwalls.read_map(plan(rooms=((9, 1, 18, 12),)), tracer, 1, CROP, recipe)


@needs_node
def test_the_score_tells_a_bad_offer_from_a_map_no_setting_walls(tracer, tmp_path):
    door = [X0 + 7 * PITCH, Y0 + 4 * PITCH, X0 + 7 * PITCH, Y0 + 5 * PITCH]
    scene = {"crop": mapwalls.crop_block(CROP), "grid": GRID.block(), "walls": {"mode": "grid", "threshold": 128, "corrections": []}}
    rows = [{"id": "synth.a", "pages": [1], "scene": scene}, {"id": "synth.b", "pages": [1], "scene": scene}]
    rows.append({"id": "synth.c", "pages": [1], "scene": {**scene, "walls": {**scene["walls"], "corrections": [{"line": door, "is": "door"}]}}})
    at = tmp_path / "module" / "register" / "synth"
    at.mkdir(parents=True)
    (at / "scenes.json").write_text(json.dumps(rows), encoding="utf-8")
    kept = mapwalls.finished(tmp_path / "module", ["synth"])
    assert [r["id"] for r in kept] == ["synth.a", "synth.c"], "two rows of one drawing are scored once"
    plain, corrected = (mapwalls.score(r, plan(), tracer) for r in kept)
    assert plain["own"]["grid"]["rooms"] == plain["best"]["rooms"] == plain["bare"]["rooms"] == [1, 1]
    assert plain["grid"]["pitch"] == pytest.approx(1, abs=0.004)
    assert corrected["bare"]["rooms"] == corrected["best"]["rooms"] == [0, 2], "only the correction parts the rooms"


def test_the_tabletop_file_starts_on_a_grid_line_and_places_every_wall():
    walls = [
        {"c": [X0 + 2 * PITCH, Y0 + 2 * PITCH, X0 + 5 * PITCH, Y0 + 2 * PITCH], "door": 0},
        {"c": [X0 + 5 * PITCH, Y0 + 2 * PITCH, X0 + 5 * PITCH, Y0 + 3 * PITCH], "door": 1},
        {"c": [X0 + 2 * PITCH, Y0 + 2 * PITCH, X0 + 2 * PITCH, Y0 + 3 * PITCH], "door": 2},
        {"c": [X0 + 2 * PITCH, Y0 + 3 * PITCH, X0 + 3 * PITCH, Y0 + 3 * PITCH], "door": 0, "invisible": True},
        {"c": [X0 + 3 * PITCH, Y0 + 3 * PITCH, X0 + 4 * PITCH, Y0 + 3 * PITCH], "door": 0, "terrain": True},
    ]
    sheet = mapwalls.on_squares(plan()(CROP, 6)[0], CROP, GRID, 60)
    made = mapwalls.uvtt(walls, GRID, CROP, sheet, 60)
    size = made["resolution"]["map_size"]
    assert size == {"x": COLS + 2, "y": ROWS + 2}, "the margin round the squares takes a square each side"
    image = Image.open(io.BytesIO(base64.b64decode(made["image"])))
    assert image.size == (size["x"] * 60, size["y"] * 60)
    assert made["line_of_sight"][0] == [{"x": 3, "y": 3}, {"x": 6, "y": 3}]
    assert len(made["line_of_sight"]) == 2, "a secret door is a plain wall there"
    assert [p["closed"] for p in made["portals"]] == [True, False]
    assert made["portals"][0]["position"] == {"x": 6, "y": 3.5} and len(made["objects_line_of_sight"]) == 1
    assert mapwalls.counts(walls) == {"walls": 1, "doors": 1, "secret_doors": 1, "seen_through": 2}
    # The picture under the walls is where the walls say: the first room's corner square is floor, the one outside it rock.
    assert image.getpixel((3 * 60 + 30, 3 * 60 + 30))[0] > 200 and image.getpixel((2 * 60 + 30, 2 * 60 + 30))[0] < 60


def test_rooms_that_leak_to_the_edge_are_not_met():
    def ring(gap):
        x, y, p = X0 + 3 * PITCH, Y0 + 3 * PITCH, 4 * PITCH
        sides = [[x, y, x + p, y], [x + p, y, x + p, y + p], [x + p, y + p, x, y + p], [x, y + p, x, y + gap]]
        return [{"c": c, "door": 0} for c in sides]

    assert mapwalls.rooms_met(ring(0), ring(0), GRID, CROP) == (1, 1)
    assert mapwalls.rooms_met(ring(0), ring(PITCH), GRID, CROP) == (0, 1)


def test_a_missing_tracer_is_named(tmp_path, monkeypatch):
    monkeypatch.delenv(mapwalls.TRACER_ENV, raising=False)
    with pytest.raises(MapWallsError, match=mapwalls.TRACER_ENV):
        mapwalls.tracer_path()
    with pytest.raises(MapWallsError, match="wall-trace.mjs"):
        mapwalls.tracer_path(tmp_path)


@needs_node
def test_the_command_writes_the_map_and_a_recipe_it_goes_by(tmp_path, tracer, capsys):
    pymupdf = pytest.importorskip("pymupdf")
    pytest.importorskip("pypdfium2")
    from synth import FINGERPRINT, PAGE_H, PAGE_W, BookBuilder, profile_for

    from ttrpg_extract import cli, store
    from ttrpg_extract.models import BBox

    b = BookBuilder()
    b.text("Vaulting lets a roller hop over a low gribble wall.")
    art = b.add("", "picture", bbox=BBox(x0=100, top=200, x1=100 + CROP[2], bottom=200 + CROP[3]))
    book = b.build()
    root = tmp_path / "data"
    store.save_extraction(root, "synth", {}, book)
    store.save_profile(root, profile_for(book))
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    buf = io.BytesIO()
    plan()(CROP, 6)[0].save(buf, format="PNG")
    page.insert_image(pymupdf.Rect(100, 200, 100 + CROP[2], 200 + CROP[3]), stream=buf.getvalue())
    doc.set_metadata({"title": FINGERPRINT.title})
    doc.save(str(tmp_path / "book.pdf"))
    module = str(tmp_path / "module")
    asked = ["--data-dir", str(root), "walls", "--book", "synth", "--picture", art.id.rsplit("/", 1)[-1], "--pdf", str(tmp_path / "book.pdf"), "--tracer", module, "--feet", "10"]
    name, home = art.id.rsplit("/", 1)[-1], root / "synth" / "walls"
    assert cli.main([*asked, "--pick", "grid"]) != 0 and not home.exists(), "nothing is offered yet"
    assert cli.main(asked) == cli.EXIT_GATE
    assert {p.name for p in home.iterdir()} == {f"{name}.recipe.json", f"{name}.grid.png"}
    assert cli.main([*asked, "--pick", "grid"]) == 0
    assert {p.name for p in home.iterdir()} == {f"{name}.recipe.json", f"{name}.grid.png", f"{name}.walls.json", f"{name}.uvtt", f"{name}.png"}
    recipe = json.loads((home / f"{name}.recipe.json").read_text(encoding="utf-8"))
    assert recipe["grid"]["distance"] == 10 and recipe["extraction"] == book.extraction_id
    assert recipe["grid"]["box"]["w"] == pytest.approx(PITCH, rel=0.01)
    walls = json.loads((home / f"{name}.walls.json").read_text(encoding="utf-8"))["walls"]
    assert walls and json.loads((home / f"{name}.uvtt").read_text(encoding="utf-8"))["line_of_sight"]
    assert cli.main(asked) != 0 and "a recipe is stored" in capsys.readouterr().out
    recipe["walls"]["corrections"] = [{"line": walls[0]["c"], "is": "secret"}]
    store.write_json(home / f"{name}.recipe.json", recipe)
    assert cli.main([*asked, "--retrace"]) == 0
    assert "1 correction(s)" in capsys.readouterr().out
    assert len(json.loads((home / f"{name}.walls.json").read_text(encoding="utf-8"))["walls"]) == len(walls) + 1
