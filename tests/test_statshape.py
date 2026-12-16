"""Stat lines told apart by their field labels; prose marks and what may be cut."""

from __future__ import annotations

from ttrpg_extract import statshape
from ttrpg_extract.statshape import ACKS, SHADOWDARK

# Invented creatures, written in each game's notation.
SD_LINE = "AC 13 (hide), HP 9, ATK 1 claw +2 (1d4), MV near, S +1, D +2, C +0, I -2, W +1, Ch -1, AL N, LV 2"
ACKS_LINE = "Spd 90', AC 4, HD 2, hp 9, ATK 1 (claw 9+), D 1d4 slashing, Save F2, ML +1, AL N, XP 20"


def test_each_line_is_its_own_games():
    assert statshape.is_stat_line(SD_LINE, SHADOWDARK)
    assert not statshape.is_stat_line(SD_LINE, ACKS)
    assert statshape.is_stat_line(ACKS_LINE, ACKS)
    assert not statshape.is_stat_line(ACKS_LINE, SHADOWDARK)
    assert statshape.which(SD_LINE) == "shadowdark"
    assert statshape.which(ACKS_LINE) == "acks"


def test_shared_labels_alone_make_no_line():
    shared = "AC 5, ATK 2 bites, AL C"
    assert statshape.which(shared) is None
    assert statshape.own_labels(ACKS_LINE, ACKS, SHADOWDARK) == ("Spd", "HD", "hp", "D", "Save", "ML", "XP")


def test_a_line_broken_across_blocks_is_read_from_its_parts():
    first, rest = SD_LINE[:40], SD_LINE[40:]
    assert statshape.labels(first, SHADOWDARK) == ("AC", "HP", "ATK")
    assert statshape.which(first + " " + rest) == "shadowdark"


def test_prose_is_not_a_stat_line_but_carries_marks():
    prose = "Whoever wades in must pass DC 14 DEX with ADV or sink (near) the reeds (CR pg 31)."
    assert statshape.which(prose) is None
    kinds = [k for k, _s, _e in statshape.marks(prose, SHADOWDARK)]
    assert kinds == ["difficulty", "ability", "advantage", "range", "rulebook"]


def test_only_a_bracket_of_marks_is_cuttable():
    text = "Cast Glimmer (CR pg 55) over the water, and the reeds (near) wilt (they are old)."
    spans = statshape.cuttable(text, SHADOWDARK)
    assert [text[s:e] for s, e in spans] == [" (CR pg 55)", " (near)"]
    assert statshape.cut(text, spans) == "Cast Glimmer over the water, and the reeds wilt (they are old)."


def test_a_bracket_with_other_words_is_not_cuttable():
    text = "The bow (far, and only by day) fires twice."
    assert statshape.cuttable(text, SHADOWDARK) == ()


def test_a_stat_line_keeps_each_label_with_its_value_and_a_short_bracket_whole():
    text = "Bog Hound: Spd 60', AC 6, HD 2, ATK 1 (bite 1d4), AL N, XP 20 and a heap of old bones"
    spans = {text[s:e] for s, e in statshape.kept(text, statshape.ACKS)}
    assert {"Spd 60'", "AC 6", "HD 2", "ATK 1", "(bite 1d4)", "AL N"} <= spans
    assert "XP 20" in spans  # a value that runs on past the longest kept is kept to its own word


def test_a_stat_line_is_cut_down_to_the_fields_a_monster_block_prints():
    line = "Stat Line: AC 9, Spd 20', hp 47, ATK 1 (axe 3+), D 1d8, Init +0, Surprise +1, ML +4, AL Lawful"
    assert statshape.trimmed(line, statshape.ACKS) == "Stat Line: AC 9, Spd 20', hp 47, ATK 1 (axe 3+), D 1d8, ML +4, AL Lawful"
    mount = 'Mount: "Vorl", a warbeast (Spd 90, AC 7, hp 18, ML +3) and its saddle'
    assert statshape.trimmed(mount, statshape.ACKS) == mount  # its name stays, and the bracket is one part


def test_shared_concepts_say_what_a_line_of_another_game_stands_for():
    assert statshape.concepts("AC 15, HP 20, ATK 1 club, S +3, AL L, LV 5", statshape.SHADOWDARK) >= {"armour", "hits", "attack", "abilities", "level"}
    assert statshape.concepts("Attributes: STR 16, INT 8", statshape.ACKS) == {"abilities"}
    assert statshape.concepts("11th Level Paladin", statshape.ACKS) == {"level"}
    assert statshape.concepts("Saving Throws: Paralysis 10+", statshape.ACKS) == frozenset()
