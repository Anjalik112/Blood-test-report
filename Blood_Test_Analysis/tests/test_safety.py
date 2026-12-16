"""Unit tests for safety.py: LLM inputs, critical values and the output verifier."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from report_parser import abnormal_list, findings_table, parse_results  # noqa: E402
from safety import build_llm_inputs, critical_alerts, critical_message, verify_output  # noqa: E402

REPORT = """Name : Asha Verma Age/Gender : 34 Years/FEMALE
Mobile : 9876543210 Reg No : ABC12345
Address : 12 Example Road, Pune
Hemoglobin (Hb) 10.8 Low 12.0 - 15.0 g/dL
Platelet Count 2,10,000 /cumm 1,50,000 - 4,10,000
Total Leukocyte Count (TLC) 7.2 thou/mm3 4.0 - 10.0
"""
ROWS = parse_results(REPORT)


def test_llm_inputs_contain_no_personal_data():
    inputs = build_llm_inputs("Is my haemoglobin okay?", findings_table(ROWS), abnormal_list(ROWS), "notes", "routine")
    blob = " ".join(str(v) for v in inputs.values())
    for personal in ("Asha", "Verma", "9876543210", "ABC12345", "Example Road", "34 Years", "FEMALE"):
        assert personal not in blob
    assert "report_text" not in inputs
    assert "Hemoglobin (Hb): 10.8 g/dL (range 12.0 - 15.0) -> low" in inputs["findings_table"]


def test_critical_values_detected_with_unit_conversion():
    rows = parse_results("Hemoglobin 6.4 g/dL 13.0 - 17.0\nPlatelet Count 35,000 /cumm 1,50,000 - 4,10,000\n"
                         "Total WBC count 9000 cumm 4000-11000\nGlucose Random 520 mg/dL 70 - 140")
    hits = [h["test"] for h in critical_alerts(rows)]
    assert hits == ["Hemoglobin", "Platelet Count", "Glucose Random"]
    msg = critical_message(critical_alerts(rows))
    assert msg.startswith("Important: Hemoglobin (6.4 g/dL)") and "are at a level" in msg


def test_platelets_in_thousands_are_not_critical():
    rows = parse_results("PLATELET COUNT 155 150-410 10^3/uL HF & EI\nMEAN PLATELET VOLUME(MPV) 9.5 7.54 - 11.24 fL")
    assert critical_alerts(rows) == []
    assert critical_message([]) == ""


def test_absolute_counts_are_not_treated_as_total_wbc():
    rows = parse_results("ABSOLUTE LYMPHOCYTE COUNT 0.9 1.00-3.00 10^3/uL CALCULATED")
    assert critical_alerts(rows) == []


def test_verifier_keeps_supported_sentences():
    text = ("Your haemoglobin is 10.8 g/dL, below the range of 12.0 to 15.0 g/dL.\n"
            "Your platelet count of 2,10,000 is normal. Ask your doctor about an iron study.")
    clean, removed = verify_output(text, ROWS)
    assert removed == [] and clean == text


def test_verifier_removes_wrong_values():
    clean, removed = verify_output("Your haemoglobin is 9.2 g/dL, which is low. Eat leafy greens.", ROWS)
    assert len(removed) == 1 and "9.2" in removed[0]["reason"]
    assert "9.2" not in clean and "Eat leafy greens." in clean and "safety check removed one sentence" in clean


def test_verifier_removes_medicines_doses_and_diagnoses():
    text = ("Start iron tablets twice a day. You have iron deficiency anaemia. "
            "Take 1000 mcg of B12. Insulin helps control blood sugar. Drink water.")
    clean, removed = verify_output(text, ROWS)
    reasons = [r["reason"] for r in removed]
    assert reasons == ["named a medicine or a dose", "stated a diagnosis", "named a medicine or a dose"]
    assert "Insulin helps control blood sugar." in clean and "Drink water." in clean


def test_verifier_ignores_durations_and_numbers_in_the_question():
    text = "With haemoglobin at 10.8, keep cardio to 15–20 minutes, 3 to 4 times a week, and sleep 8 hours."
    assert verify_output(text, ROWS)[1] == []
    assert verify_output("Your haemoglobin target of 13 is above 10.8.", ROWS, query="Can I reach 13?")[1] == []


def test_verifier_live_false_positives_are_kept():
    # two sentences the live model wrote that an earlier version removed by mistake
    rows = parse_results("Platelet Count 150000 Borderline 150000 - 410000 cumm")
    text = ("Your platelet count is 150\u202f000 cumm, which is at the lower end of the reference range (150\u202f000 \u2013 410\u202f000 cumm). "
            "It is technically within the normal limits, so it may be worth discussing with your clinician if you have any symptoms or risk factors.")
    assert verify_output(text, rows)[1] == []


def test_spaced_thousands_still_checked():
    rows = parse_results("Platelet Count 150000 Borderline 150000 - 410000 cumm")
    assert len(verify_output("Your platelet count is 120 000 cumm.", rows)[1]) == 1
