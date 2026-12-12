from ttrpg_extract import textnorm as t


def test_fold_ignores_run_seams():
    assert t.fold("P ROFICIENCIES") == t.fold("Proficiencies")
    assert t.fold("1, 500gp") == t.fold("1,500gp")


def test_fold_expands_ligatures_and_unifies_quotes_and_dashes():
    assert t.fold("ﬁghter’s “shield” – wall") == t.fold("fighter's \"shield\" - wall")


def test_fold_removes_control_characters():
    assert t.fold("Lair\x8d 20%") == t.fold("Lair 20%")


def test_contains_is_exact_after_folding():
    block = "A tumbler may roll past one foe each round."
    assert t.contains(block, "roll past  one foe")
    assert not t.contains(block, "roll past two foes")
    assert not t.contains(block, "")
    assert not t.contains(block, "   ")


def test_ends_sentence_allows_trailing_quote_or_bracket():
    assert t.ends_sentence("It ends here.")
    assert t.ends_sentence('He said "stop!"')
    assert t.ends_sentence("(see the table above.)")
    assert not t.ends_sentence("It carries on to the")
    assert not t.ends_sentence("Tumbling")


def test_opening_case():
    assert t.opens_lowercase("and then continues")
    assert not t.opens_lowercase("And then starts")
    assert t.opens_capital("3. Hallway")
    assert not t.opens_lowercase("1234")


def test_has_real_word_rejects_control_and_digit_noise():
    assert not t.has_real_word("\x8d \x8d")
    assert not t.has_real_word("12 / 4")
    assert t.has_real_word("AC 4")


def test_unclosed_bracket_marks_a_wrapped_list_tail():
    assert t.has_unclosed_bracket("Stone Wizard, Wizard]")
    assert not t.has_unclosed_bracket("[Reed Wizard, Wizard]")
    assert not t.has_unclosed_bracket("No brackets at all")


def test_snippet_never_exceeds_forty_characters():
    long = "word " * 40
    assert len(t.snippet(long)) == 40
    assert len(t.snippet(long, 400)) == 40
    assert len(t.snippet(long, 10)) == 10
    assert t.snippet("short") == "short"


# -- characters that are not text ----------------------------------------------

LOST, BULLET, ICON = chr(0xFFFD), chr(0x8D), chr(0xE90B)


def test_unreadable_is_the_replacement_character_controls_and_private_use():
    assert all(t.is_unreadable(c) for c in (LOST, BULLET, ICON, chr(2), chr(0xF0000)))
    text_or_space = ("a", " ", "\n", "\t", "\r", chr(0xAD), chr(0x200B), chr(0xE9), chr(0x2022))
    assert not any(t.is_unreadable(c) for c in text_or_space)


def test_unreadable_runs_are_maximal_and_in_order():
    assert t.unreadable_runs(f"{BULLET} Key: {LOST * 3}CON {ICON}") == ((0, 1), (7, 3), (14, 1))
    assert t.unreadable_runs("plain text, 1d6") == ()
    assert t.unreadable_runs(LOST * 4) == ((0, 4),)


def test_readable_removes_runs_and_keeps_rows_and_every_other_character():
    text = f"{BULLET} | Key: {LOST * 4}CON\n{BULLET} | Dice:{LOST * 3} 1d6\nplain  row "
    assert t.readable(text) == "| Key: CON\n| Dice: 1d6\nplain  row "
    assert t.readable("no  change ") == "no  change "


def test_clean_and_fold_never_carry_an_unreadable_character():
    text = f"Key Attribute:{LOST * 9}CON"
    assert t.clean(text) == "Key Attribute: CON"
    assert t.fold(text) == "keyattribute:con"
    assert t.contains(text, "Attribute: CON")
    assert t.clean(f"1d6 {ICON} damage") == "1d6 damage"
    assert t.snippet(LOST * 60) == ""
    assert not t.has_real_word(f"{LOST * 5} {ICON}")
