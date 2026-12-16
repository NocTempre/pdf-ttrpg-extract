import json

from ttrpg_extract import naming, paths


def test_a_book_is_called_by_the_name_given_then_its_title_then_its_file_then_its_folder():
    assert naming.name("Given", "Own", "File", "f") == "Given"
    assert naming.name("", "Own", "File", "f") == "Own"
    assert naming.name("", "", "File", "f") == "File"
    assert naming.name("", "", "", "f") == "f"


def test_a_product_code_is_offered_only_from_capitals_and_a_short_number():
    assert naming.suggest("QX4 The Vorl Hold") == "QX4"
    assert naming.suggest("vorl_QRS-12_hold") == "QRS12"
    assert naming.suggest("", "Book of Vorls ZZ 7") == "ZZ7"
    for none in ("qx4 lower case", "Q 12 one capital", "QX1234 four figures", "QX12% a share", "AQX12B inside a word", ""):
        assert naming.suggest(none) == "", none


def test_a_code_is_listed_before_the_name_unless_the_name_opens_with_it():
    assert naming.label("The Vorl Hold", "QX4") == "QX4 The Vorl Hold"
    assert naming.label("qx4: The Vorl Hold", "QX4") == "qx4: The Vorl Hold"
    assert naming.label("The Vorl Hold", "") == "The Vorl Hold"
    assert naming.clean(" a \n\x00 b ", 3) == "a b"


def test_a_book_is_named_from_the_data_directory(tmp_path):
    home = tmp_path / naming.HOME
    home.mkdir()
    (home / "books.json").write_text(json.dumps({"d1": {"alias": "vh", "path": "/in/Vorl_Hold.pdf"}}), encoding="utf-8")
    assert naming.named(tmp_path, "vh") == "Vorl Hold" and naming.named(tmp_path, "zz") == "zz"
    document = paths.stream_dir(tmp_path, "vh") / "document.json"
    document.parent.mkdir(parents=True)
    document.write_text(json.dumps({"metadata": {"Title": "The Vorl Hold"}}), encoding="utf-8")
    assert naming.named(tmp_path, "vh") == "The Vorl Hold"
    (home / "control.json").write_text(json.dumps({"names": {"vh": "Hold"}, "codes": {"vh": "QX4"}}), encoding="utf-8")
    assert naming.labelled(tmp_path, "vh") == "QX4 Hold" and naming.code(tmp_path, "zz") == ""
