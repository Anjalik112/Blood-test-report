"""Build two synthetic lab reports (clearly marked as not real) for the parser eval.

They cover layouts the two public samples don't: "< 200" and "> 40" ranges, "up to",
Indian thousands separators (1,50,000), H/L flags, values exactly on a limit, a value
with the unit after the range, a two-page report with a repeated header, and critical
values. The expected rows are written to labels.json from the same data, not from the parser.

Run from Blood_Test_Analysis/:  python evals/make_synthetic_reports.py
"""
import json
import os

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))

# (line as printed, test, value, expected status)
LIPID_KFT_PAGES = [
    [
        ("LIPID PROFILE", None, None, None),
        ("Total Cholesterol 232 H mg/dL < 200", "Total Cholesterol", 232, "high"),
        ("Triglycerides 150 mg/dL < 150", "Triglycerides", 150, "at limit"),
        ("HDL Cholesterol 36 L mg/dL > 40", "HDL Cholesterol", 36, "low"),
        ("LDL Cholesterol 151 mg/dL < 100", "LDL Cholesterol", 151, "high"),
        ("VLDL Cholesterol 30 mg/dL 5 - 40", "VLDL Cholesterol", 30, "normal"),
        ("Non-HDL Cholesterol 196 mg/dL < 130", "Non-HDL Cholesterol", 196, "high"),
        ("LIVER FUNCTION TEST", None, None, None),
        ("SGPT (ALT) 52 U/L up to 40", "SGPT (ALT)", 52, "high"),
        ("SGOT (AST) 28 U/L up to 40", "SGOT (AST)", 28, "normal"),
        ("Bilirubin Total 1.2 mg/dL 0.3 – 1.2", "Bilirubin Total", 1.2, "at limit"),
        ("Albumin 4.1 3.5 - 5.2 g/dL", "Albumin", 4.1, "normal"),
    ],
    [
        ("KIDNEY FUNCTION TEST", None, None, None),
        ("Urea 18 mg/dL 15 to 40", "Urea", 18, "normal"),
        ("Creatinine 1.42 mg/dL 0.60 - 1.30 H", "Creatinine", 1.42, "high"),
        ("Uric Acid 7.0 mg/dL 3.5 - 7.0", "Uric Acid", 7.0, "at limit"),
        ("Sodium 138 mmol/L 136 - 145", "Sodium", 138, "normal"),
        ("Potassium 3.4 L mmol/L 3.5 - 5.1", "Potassium", 3.4, "low"),
        ("Vitamin D (25-OH) 18 ng/mL >= 30", "Vitamin D (25-OH)", 18, "low"),
        ("HbA1c 6.1 % 4.0 - 5.6", "HbA1c", 6.1, "high"),
        ("URINE GLUCOSE NOT DETECTED NOT DETECTED", None, None, None),
    ],
]

CRITICAL_CBC_PAGES = [[
    ("COMPLETE BLOOD COUNT", None, None, None),
    ("Haemoglobin 6.4 L g/dL 12.0 - 15.0", "Haemoglobin", 6.4, "low"),
    ("Total Leucocyte Count 32,500 H /cumm 4,000 - 11,000", "Total Leucocyte Count", 32500, "high"),
    ("Platelet Count 38,000 L /cumm 1,50,000 - 4,10,000", "Platelet Count", 38000, "low"),
    ("RBC Count 2.9 mill/cumm 3.8 - 4.8", "RBC Count", 2.9, "low"),
    ("MCV 72 fL 83 - 101", "MCV", 72, "low"),
    ("Neutrophils 82 % 40 - 80", "Neutrophils", 82, "high"),
    ("Lymphocytes 12 % 20 - 40", "Lymphocytes", 12, "low"),
    ("Glucose Random 468 mg/dL 70 - 140", "Glucose Random", 468, "high"),
]]


def header(c, title, page, pages):
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, 800, "SYNTHETIC TEST REPORT - NOT A REAL PATIENT")
    c.setFont("Helvetica", 10)
    c.drawString(50, 782, f"Name : Test Person    Age/Gender : 40 Years/F    Lab No : SYN-0001    {title}")
    c.drawString(50, 768, "Collected : 01/12/2026 09:00 AM    Reported : 01/12/2026 05:00 PM")
    c.drawString(50, 748, "Test Result Unit Reference Range")
    c.drawString(50, 60, f"Page {page} of {pages}")


def build(name, pages):
    path = os.path.join(HERE, "samples", name)
    c = canvas.Canvas(path, pagesize=A4)
    expected = []
    for i, lines in enumerate(pages, 1):
        header(c, name.replace(".pdf", ""), i, len(pages))
        y = 725
        for text, test, value, status in lines:
            c.setFont("Helvetica-Bold" if test is None else "Helvetica", 10)
            c.drawString(50, y, text)
            y -= 18
            if test:
                expected.append({"test": test, "value": value, "status": status})
        c.showPage()
    c.save()
    return expected


if __name__ == "__main__":
    labels_path = os.path.join(HERE, "labels.json")
    labels = json.load(open(labels_path, encoding="utf-8")) if os.path.exists(labels_path) else {}
    labels["synthetic_lipid_lft_kft.pdf"] = {"source": "synthetic (this script)", "rows": build("synthetic_lipid_lft_kft.pdf", LIPID_KFT_PAGES)}
    labels["synthetic_critical_cbc.pdf"] = {"source": "synthetic (this script)", "rows": build("synthetic_critical_cbc.pdf", CRITICAL_CBC_PAGES)}
    json.dump(labels, open(labels_path, "w", encoding="utf-8"), indent=1)
    print("wrote", len(labels), "label sets")
