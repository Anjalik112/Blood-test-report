"""Unit tests for report_parser.py (no network, no LLM)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from report_parser import flag_disagreements, parse_line, parse_results  # noqa: E402


def row(line):
    r = parse_line(line)
    assert r is not None, f"did not parse: {line}"
    return r


def test_plain_range_unit_before():
    r = row("Hemoglobin 15.00 g/dL 13.00 - 17.00")
    assert (r["test"], r["value"], r["unit"], r["range"], r["status"]) == ("Hemoglobin", 15.0, "g/dL", "13.00 - 17.00", "normal")


def test_range_before_unit_with_method_after():
    r = row("HEMOGLOBIN 13.2 13.0-17.0 g/dL SLS HEMOGLOBIN")
    assert (r["value"], r["unit"], r["status"]) == (13.2, "g/dL", "normal")


def test_less_than_range():
    r = row("Total Cholesterol 230 mg/dL < 200")
    assert (r["range"], r["status"], r["low"], r["high"]) == ("< 200", "high", None, 200.0)
    assert row("BASOPHILS 0.2 <2.0 % FLOWCYTOMETRY")["status"] == "normal"


def test_greater_than_range():
    r = row("HDL Cholesterol 35 mg/dL > 40")
    assert (r["range"], r["status"]) == ("> 40", "low")
    assert row("HDL Cholesterol 52 mg/dL > 40")["status"] == "normal"
    assert row("Vitamin D 30 ng/mL >= 30")["status"] == "at limit"


def test_up_to_and_en_dash_and_to():
    assert row("SGPT (ALT) 45 U/L up to 40")["status"] == "high"
    assert row("Urea 22 mg/dL 15 – 40")["status"] == "normal"
    assert row("Creatinine 1.4 mg/dL 0.6 to 1.3")["status"] == "high"


def test_values_on_a_limit():
    assert row("RBC Count 4.50 mill/mm3 4.50 - 5.50")["status"] == "at limit"
    assert row("MCH 32.00 pg 27.00 - 32.00")["status"] == "at limit"


def test_indian_and_western_thousands_separators():
    r = row("Platelet Count 1,20,000 /cumm 1,50,000 - 4,10,000")
    assert (r["value"], r["low"], r["high"], r["status"], r["range"]) == (120000.0, 150000.0, 410000.0, "low", "150000 - 410000")
    assert row("Platelet Count 450,000 /uL 150,000 - 410,000")["status"] == "high"


def test_lab_flags_word_and_letter():
    assert row("Hemoglobin (Hb) 12.5 Low 13.0 - 17.0 g/dL")["lab_flag"] == "Low"
    r = row("Glucose Fasting 132 H mg/dL 70 - 100")
    assert (r["lab_flag"], r["status"], r["unit"]) == ("High", "high", "mg/dL")
    assert row("Ferritin 8 ng/mL 15 - 150 L")["lab_flag"] == "Low"


def test_flag_disagreement_is_reported():
    rows = [row("Hemoglobin 14.0 Low 13.0 - 17.0 g/dL")]
    assert [r["test"] for r in flag_disagreements(rows)] == ["Hemoglobin"]


def test_non_results_are_skipped():
    for line in [
        "Name : DUMMY Age/Gender : 25 Years/MALE",
        "Sample Coll Dt : 31-01-2026 10:09 AM Reg Date : 31-01-2026 04:49 PM",
        "Page 1 of 2",
        "GLUCOSE NOT DETECTED NOT DETECTED Oxidase",
        "PUS CELLS/WBCS 2-4 0-5 /HPF MICROSCOPY",
        "DELHI 110085",
        "Haemoglobin 11.8 11.6 12.0 11.7 11.6 g/dl 12.0 - 15.0",   # multi-date trend table
        "Plot no 6,7 & 8 Fifth Floor Aakriti Business Center,",
    ]:
        assert parse_line(line) is None, line


def test_multi_page_text_with_repeated_headers():
    page = "Name : DUMMY\nTests Results Biological Ref Range Units Method\n{row}\nPage {n} Of 2"
    text = "\n".join([page.format(row="HEMOGLOBIN 13.2 13.0-17.0 g/dL", n=1),
                      page.format(row="TSH 5.6 0.35 - 4.94 uIU/ML CLIA", n=2)])
    rows = parse_results(text)
    assert [(r["test"], r["status"]) for r in rows] == [("HEMOGLOBIN", "normal"), ("TSH", "high")]


def test_empty_text_gives_no_rows():
    assert parse_results("") == []
    assert parse_results("This PDF is a scanned image\nwith no text layer") == []
