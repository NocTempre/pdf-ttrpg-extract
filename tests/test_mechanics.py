"""Mechanical items located by notation on a synthetic book: stats, treasure, prose marks."""

from __future__ import annotations

from synth import BookBuilder, profile_for

from ttrpg_extract import mechanics
from ttrpg_extract.calibration import Calibration

# An invented creature in two games' notation.
SD = "AC {ac}, HP 9, ATK 1 claw +2 (1d4), MV near, S +1, D +2, C +0, I -2, W +1, Ch -1, AL N, LV 2"
ACKS = "{name}: Spd 90', AC 4, HD 2, hp 9, ATK 1 (claw 9+), D 1d4 slashing, Save F2, ML +1, AL N, XP 20"


def book() -> tuple[Calibration, dict]:
    b = BookBuilder()
    ids = {}
    ids["room"] = b.heading("1. THE VORL PIT")
    ids["prose"] = b.text("Whoever climbs out must pass DC 12 DEX or slide back.")
    ids["cut"] = b.text("A bell (CR pg 5) hangs over the lip.")
    ids["vorl"] = b.heading("Vorl (2)")
    ids["tagline"] = b.text("Mossy, toothy and slow.")
    ids["vorl_stats"] = b.text(SD.format(ac=13))
    ids["vorl_ability"] = b.text("Gnash. A bitten hero drops what it holds.")
    ids["name_line"] = b.text("Old Mot the Grub (1)")
    ids["mot_head"] = b.text("AC 12, HP")
    ids["mot_stats"] = b.text("9, ATK 1 bite +1 (1d6), MV near, S +0, D +0, C +1, I -3, W +0, Ch -2, AL N, LV 1")
    ids["treasure"] = b.text("Treasure:")
    ids["treasure_item"] = b.add("Brass bell (5 gp)", "list_item")
    b.page_turn()
    ids["other_room"] = b.heading("2. EMPTY HALL")
    ids["acks"] = b.text(ACKS.format(name="Vorl"))
    built = b.build()
    return Calibration(built, profile_for(built)), {k: v.id for k, v in ids.items()}


def by_first(found) -> dict:
    return {it.block_ids[0]: it for it in found.items}


def test_stats_hold_their_abilities_and_name_their_heading_and_room():
    cal, ids = book()
    items = by_first(mechanics.locate(cal))
    vorl = items[ids["vorl_stats"]]
    assert (vorl.kind, vorl.game) == ("stats", "shadowdark")
    assert vorl.block_ids == (ids["vorl_stats"], ids["vorl_ability"])  # the tagline stays
    assert (vorl.name, vorl.heading_id, vorl.room_id) == ("Vorl", ids["vorl"], ids["room"])
    assert items[ids["acks"]].game == "acks"


def test_a_name_line_and_a_broken_stat_line_go_with_the_stats():
    cal, ids = book()
    items = by_first(mechanics.locate(cal))
    mot = items[ids["name_line"]]
    assert mot.block_ids == (ids["name_line"], ids["mot_head"], ids["mot_stats"])
    assert mot.name == "Old Mot the Grub" and mot.heading_id is None
    assert ids["vorl_stats"] in items and ids["name_line"] not in items[ids["vorl_stats"]].block_ids


def test_treasure_and_prose_marks():
    cal, ids = book()
    items = by_first(mechanics.locate(cal))
    assert items[ids["treasure"]].block_ids == (ids["treasure"], ids["treasure_item"])
    assert items[ids["treasure"]].room_id == ids["room"]
    prose = items[ids["prose"]]
    assert prose.kind == "notation" and set(prose.marks) == {"difficulty", "ability"} and prose.cuts == ()
    assert items[ids["cut"]].cuts == (" (CR pg 5)",)


def test_only_the_games_asked_for_and_pages_skipped():
    cal, ids = book()
    found = mechanics.locate(cal, ["shadowdark"], skip_pages=[1])
    assert not found.items
    found = mechanics.locate(cal, ["acks"])
    assert [it.block_ids[0] for it in found.items if it.kind == "stats"] == [ids["acks"]]


def test_names_compare_numbers_words_and_plurals():
    assert mechanics.key("1 0. HALL OF REEDS") == mechanics.key("10. Hall of reeds:")
    assert mechanics.names("17. THE SHRINE OF MOSS", "1 7. SHRINE OF MOSS")
    assert not mechanics.names("17. THE SHRINE OF MOSS", "18. SHRINE OF MOSS")
    assert mechanics.names("Cultist (7)", "Cultists (1 )")
    assert mechanics.names("Shadows", "ULRIC/THE DARK SHADOW")
    assert not mechanics.names("Shadows", "ULRIC/THE DARK SHADOW", strict=True)
    assert mechanics.capitals("4. CLOISTER") and not mechanics.capitals("Vorl (2)")


def test_a_stored_tag_no_item_holds_is_named():
    cal, ids = book()
    found = mechanics.locate(cal)
    tagged = {ids["vorl_stats"], ids["tagline"], ids["vorl"], ids["name_line"], "#/texts/999"}
    assert mechanics.witness(cal, found, tagged) == (ids["tagline"],)
