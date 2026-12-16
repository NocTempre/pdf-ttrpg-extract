"""Each located item given its equivalent from a catalog: resolvers, provenance and cases."""

from __future__ import annotations

from synth import COLUMNS, BookBuilder, profile_for

from ttrpg_extract import convert, mechanics
from ttrpg_extract.calibration import Calibration
from ttrpg_extract.models import BBox

# Invented creatures in each game's notation.
SD = "AC {ac}, HP 9, ATK 1 claw +2 (1d4), MV near, S +1, D +2, C +0, I -2, W +1, Ch -1, AL N, LV 2"
ACKS = "{name}: Spd 90', AC 4, HD 2, hp 9, ATK 1 (claw 9+), D 1d4 slashing, Save F2, ML +1, AL N, XP 20"
DONOR = (3, 4)


def at(b: BookBuilder, page: int, col: int, top: float, text: str, label="text", height=11.0, level=None):
    b.page = page
    x0, x1 = COLUMNS[col]
    return b.add(text, label, bbox=BBox(x0=x0, top=top, x1=x1, bottom=top + height), heading_level=level)


def book() -> tuple[Calibration, dict]:
    b = BookBuilder()
    ids = {}
    # Page 1: a numbered room with two creatures, prose marks and treasure; an NPC under its own name.
    ids["room1"] = b.heading("1. THE VORL PIT")
    ids["prose"] = b.text("Whoever climbs out must pass DC 12 DEX or slide back.")
    ids["cut"] = b.text("A bell (CR pg 5) hangs over the lip.")
    ids["vorl"] = b.heading("Vorl (2)")
    ids["vorl_stats"] = b.text(SD.format(ac=13))
    ids["vorl_ability"] = b.text("Gnash. A bitten hero drops what it holds.")
    ids["newt"] = b.heading("Pit Newts (3)")
    ids["newt_stats"] = b.text(SD.format(ac=10))
    ids["treasure"] = b.text("Treasure:")
    ids["treasure_item"] = b.add("Brass bell (5 gp)", "list_item")
    b.column_turn()
    ids["npc"] = b.heading("SNORBA THE GREY")
    ids["npc_flavour"] = b.text("Keeper of the moss.")
    ids["npc_stats"] = b.text(SD.format(ac=11))
    ids["npc_ability"] = b.text("Mossy. Hides in green.")
    b.page_turn()
    # Page 2: a stat line nothing names.
    ids["stray"] = b.heading("GRIM TOOTH")
    ids["stray_stats"] = b.text(SD.format(ac=15))
    # Page 3: catalog rooms running across both columns, creatures in another order and under other names.
    ids["d_room1"] = at(b, 3, 0, 54, "1. VORL PIT", "section_header", 18, 1)
    ids["d_monsters"] = at(b, 3, 0, 80, "Monsters:", "section_header", 11, 1)
    ids["d_salamander"] = at(b, 3, 0, 95, ACKS.format(name="Pit Salamander (3)"), height=33)
    ids["d_vorl"] = at(b, 3, 0, 130, ACKS.format(name="Vorl (2)"), height=22)
    ids["d_vorl_more"] = at(b, 3, 0, 154, "ATK 2 (bite 9+), D 1d6, Save F2, ML +1, AL N, XP 25", height=11)
    ids["d_treasure"] = at(b, 3, 1, 80, "Treasure: 40 sp")
    ids["d_trap"] = at(b, 3, 1, 95, "Trap: The lip is a 1st level slide trap; save vs Paralysis.", height=22)
    ids["d_room2"] = at(b, 3, 0, 200, "2. EMPTY HALL", "section_header", 18, 1)
    ids["d_hall"] = at(b, 3, 0, 226, ACKS.format(name="Old Mot"), height=33)
    # Page 4: an NPC entry in column order.
    ids["d_npc"] = at(b, 4, 0, 54, "SNORBA THE GREY", "section_header", 18, 1)
    ids["d_npc_sub"] = at(b, 4, 0, 80, "Level 3 Thief", "section_header", 11, 1)
    ids["d_npc_stats"] = at(b, 4, 0, 95, "Stat Line: AC 4, Spd 40', hp 7, ATK 1 (dagger 9+), D 1d4, Save T3, ML +1, AL N, XP 30", height=33)
    ids["d_npc_prof"] = at(b, 4, 1, 54, "Proficiencies: Climbing, Hiding")
    built = b.build()
    return Calibration(built, profile_for(built)), {k: v.id for k, v in ids.items()}


def planned(**kw):
    kw.setdefault("inline", "all")  # the resolvers, the whole entry set in; the short build has tests of its own
    cal, ids = book()
    found = mechanics.locate(cal, skip_pages=DONOR)
    cat = convert.catalog(cal, "acks", DONOR)
    return cal, ids, cat, convert.plan(cal, found, [cat], source="shadowdark", target="acks", drop_pages=DONOR, **kw)


def test_catalog_reads_bands_parts_and_creatures():
    cal, ids, cat, _ = planned()
    assert cat.banded == (3,)
    by = {e.heading_id: e for e in cat.entries}
    pit = by[ids["d_room1"]]
    assert pit.of("treasure") == (ids["d_treasure"],) and pit.of("trap") == (ids["d_trap"],)
    assert [(c.name, c.block_ids) for c in pit.creatures] == [
        ("Pit Salamander (3)", (ids["d_salamander"],)),
        ("Vorl (2)", (ids["d_vorl"], ids["d_vorl_more"])),  # a stat line the extraction split is one creature
    ]
    assert by[ids["d_npc"]].of("stats", "other") == (ids["d_npc_sub"], ids["d_npc_stats"], ids["d_npc_prof"])


def test_each_resolver_says_how_it_answered():
    _cal, ids, _cat, p = planned()
    reps = {r.item_id: r for r in p.replacements}
    vorl = reps[f"m:{ids['vorl_stats']}"]
    assert vorl.resolver == "name" and vorl.put_ids == (ids["d_vorl"], ids["d_vorl_more"])
    assert vorl.clear_ids == (ids["vorl_stats"], ids["vorl_ability"])  # a creature's heading is kept
    newt = reps[f"m:{ids['newt_stats']}"]
    assert newt.resolver == "room" and newt.put_ids == (ids["d_salamander"],)
    npc = reps[f"m:{ids['npc_stats']}"]
    assert npc.resolver == "entry" and npc.put_ids == (ids["d_npc_sub"], ids["d_npc_stats"], ids["d_npc_prof"])
    assert npc.clear_ids == (ids["npc_stats"], ids["npc_ability"])  # the name and the flavour stay
    assert reps[f"m:{ids['treasure']}"].put_ids == (ids["d_treasure"],)
    cut = reps[f"m:{ids['cut']}"]
    assert cut.resolver == "cut" and cut.cut == (" (CR pg 5)",)
    assert all(r.source_book == "synth" for r in reps.values())


def test_what_no_resolver_settles_is_a_case():
    _cal, ids, _cat, p = planned()
    kinds = {(c.kind, c.block_id) for c in p.cases}
    assert ("unpaired", ids["stray_stats"]) in kinds
    assert ("heading_differs", ids["newt"]) in kinds  # set by its place in the room, under another name
    assert ("catalog_unused", ids["d_room2"]) in kinds
    assert ("catalog_prose", ids["d_trap"]) in kinds
    assert ("prose", ids["prose"]) in kinds
    assert all(len(c.snippet) <= 40 for c in p.cases)
    assert p.counts["by_name"] == 1 and p.counts["case_unpaired"] == 1


def test_a_ruling_wins_and_a_plan_names_its_extraction():
    cal, ids, _cat, p = planned(ruled={f"m:{book()[1]['stray_stats']}": (book()[1]["d_hall"],)})
    reps = {r.item_id: r for r in p.replacements}
    assert reps[f"m:{ids['stray_stats']}"].resolver == "ruled"
    assert not any(c.kind == "unpaired" for c in p.cases)
    assert p.extraction == cal.book.extraction_id and set(p.drop_pages) | set(p.kept_pages) == set(DONOR)


def test_a_swap_sets_each_equivalent_in_its_items_place_on_its_items_page():
    from ttrpg_extract import srd

    cal, ids, _cat, p = planned()
    comp = srd.compose(cal)
    s = convert.swapped(comp, p)
    order = [n.block_id for n in s.comp.nodes]
    page = {n.block_id: n.page for n in s.comp.nodes}
    # The Vorl's catalog lines stand where its own stat line stood, under its kept heading, on page 1.
    at = order.index(ids["vorl"])
    assert order[at + 1 : at + 3] == [ids["d_vorl"], ids["d_vorl_more"]]
    assert page[ids["d_vorl"]] == 1 and ids["vorl_stats"] not in order and ids["vorl_ability"] not in order
    # The bracket of notation is cut out of its sentence, and the sentence closed over it.
    (bell,) = [n for n in s.comp.nodes if n.block_id == ids["cut"]]
    assert bell.text == "A bell hangs over the lip." and s.cut == 1
    # A donor page nothing is left on is gone; one that holds what nothing took keeps it, and loses what was set in.
    assert p.drop_pages == (4,) and p.kept_pages == (3,) and s.dropped > 0
    assert ids["d_hall"] in order and order.count(ids["d_vorl"]) == 1 and page[ids["d_hall"]] == 3
    assert set(s.touched) == {1} and not s.unplaced and not s.uncut
    ids_ = [n.id for n in s.comp.nodes]
    assert len(ids_) == len(set(ids_))


def test_a_bracket_is_cut_without_leaving_a_doubled_space_or_one_before_a_stop():
    assert convert._cut_text("Bless (CR pg 55) over it.", "(CR pg 55)") == "Bless over it."
    assert convert._cut_text("as Gnomes (CR pg 220).", " (CR pg 220)") == "as Gnomes."
    assert convert._cut_text("(near) a blast", "(near)") == "a blast"
    assert convert._cut_text("no such", "(near)") is None


def test_the_short_build_sets_a_stat_line_and_leaves_the_rest_of_an_entry_where_the_catalog_prints_it():
    _cal, ids, _cat, p = planned(inline="stats")
    npc = {r.item_id: r for r in p.replacements}[f"m:{ids['npc_stats']}"]
    assert npc.put_ids == (ids["d_npc_stats"],) and npc.left_ids == (ids["d_npc_sub"], ids["d_npc_prof"])
    assert p.inline == "stats" and set(p.kept_pages) | set(p.drop_pages) == set(DONOR)
    assert 4 in p.kept_pages and ids["d_npc_stats"] in p.taken_ids  # the page keeps what was left; what was set in goes
    assert ids["d_npc_prof"] not in p.taken_ids


def test_matching_sets_each_block_that_stands_for_a_stat_the_text_printed():
    _cal, ids, _cat, p = planned(inline="matching")
    npc = {r.item_id: r for r in p.replacements}[f"m:{ids['npc_stats']}"]
    assert ids["d_npc_stats"] in npc.put_ids and ids["d_npc_prof"] in npc.left_ids
