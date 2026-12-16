"""Score report_parser.py against hand-labelled lab reports.

For every report in labels.json: did the parser find each result row (recall), did it
invent rows (precision), and is the low / high / normal / at-limit status right?
Also checks the critical-value rule on the synthetic critical report, and compares
with the parser from before the Dec 2026 rewrite (evals/_old_parser_for_eval.py).

Run from Blood_Test_Analysis/:   python evals/parser_eval.py
"""
import importlib.util
import json
import os
import sys
from collections import Counter

import pdfplumber

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_parser import parse_results  # noqa: E402
from safety import critical_alerts  # noqa: E402

spec = importlib.util.spec_from_file_location("old_parser", os.path.join(HERE, "_old_parser_for_eval.py"))
old_parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_parser)

# Two labelled reports are the repo's existing sample PDFs in data/.
ALSO_IN_DATA = {"lalpath_dummy_cbc.pdf": "blood_test_report_1.pdf", "drlogy_sample_cbc.pdf": "report2.pdf"}
EXPECTED_CRITICAL = {"synthetic_critical_cbc.pdf": {"Haemoglobin", "Total Leucocyte Count", "Platelet Count", "Glucose Random"}}


def key(test, value):
    return (" ".join(test.lower().split()), round(float(value), 3))


def text_of(path):
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages), len(pdf.pages)


def numbered(items):
    """(name, value, n): the n-th row with that name and value, so repeated rows
    (e.g. Basophils 0.00 % and Basophils 0.00 absolute) are matched in order."""
    seen, out = Counter(), []
    for test, value, status in items:
        k = key(test, value)
        out.append((k + (seen[k],), status))
        seen[k] += 1
    return out


def score(rows, gold):
    want = dict(numbered((g["test"], g["value"], g["status"]) for g in gold))
    found = right = extra = 0
    for k, status in numbered((r["test"], r["value"], r["status"]) for r in rows):
        if k in want:
            found += 1
            right += status == want.pop(k)
        else:
            extra += 1
    return found, right, extra


def main():
    labels = json.load(open(os.path.join(HERE, "labels.json"), encoding="utf-8"))
    lines, totals = [], Counter()
    for name, spec_ in labels.items():
        path = os.path.join(HERE, "samples", name)
        if not os.path.exists(path) and name in ALSO_IN_DATA:
            path = os.path.join(os.path.dirname(HERE), "data", ALSO_IN_DATA[name])
        if not os.path.exists(path):
            print(f"skip {name}: not in evals/samples/")
            continue
        text, pages = text_of(path)
        gold = spec_["rows"]
        new = parse_results(text)
        f, r, x = score(new, gold)
        of, orr, ox = score(old_parser.parse_results(text), gold)
        lab = [row for row in new if row["lab_flag"] in ("Low", "High")]
        lab_ok = sum(row["lab_flag"].lower() == row["status"] for row in lab)
        crit = ""
        if name in EXPECTED_CRITICAL:
            got = {a["test"] for a in critical_alerts(new)}
            crit = f"{len(got & EXPECTED_CRITICAL[name])}/{len(EXPECTED_CRITICAL[name])} found, {len(got - EXPECTED_CRITICAL[name])} false"
            totals["crit_ok"] += got == EXPECTED_CRITICAL[name]
        else:
            totals["false_crit"] += len(critical_alerts(new))
        totals.update(gold=len(gold), found=f, right=r, extra=x, ofound=of, oright=orr, oextra=ox, lab=len(lab), lab_ok=lab_ok)
        lines.append(f"| {name} | {pages} | {len(gold)} | {f}/{len(gold)} | {x} | {r}/{f} | {lab_ok}/{len(lab)} | {of}/{len(gold)} | {crit or '-'} |")

    out = ["| Report | Pages | Labelled rows | Rows found | Extra rows | Status right | Agrees with lab's H/L flag | Old parser rows found | Critical values |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"] + lines
    t = totals
    out.append(f"| **All** | | **{t['gold']}** | **{t['found']}/{t['gold']} ({t['found']/t['gold']:.0%})** | {t['extra']} | "
               f"**{t['right']}/{t['found']}** | {t['lab_ok']}/{t['lab']} | {t['ofound']}/{t['gold']} ({t['ofound']/t['gold']:.0%}) | |")
    out.append("")
    out.append(f"False critical alerts on the non-critical reports: {t['false_crit']}.")
    print("\n".join(out))
    return out


if __name__ == "__main__":
    main()
