"""Deterministic lab-report parsing.

The LLM never decides whether a value is high or low. This module reads each
"<test> <value> [flag] <unit> <low> - <high>" row from the report text, uses the
reference range printed on the report itself, and flags it. The agents only
explain these results in plain language.
"""
from __future__ import annotations

import re

NUM = r"\d+(?:\.\d+)?"
ROW_RE = re.compile(
    rf"^([A-Za-z][A-Za-z0-9 ()/.,'%-]*?[A-Za-z)])\s+({NUM})\s+"   # test name, value
    rf"(?:(Low|High|Borderline)\s+)?"                              # optional flag printed by the lab
    rf"(?:([^\d\s<>][^\s]*)\s+)?"                                  # optional unit before the range
    rf"(?:({NUM})\s*-\s*({NUM})|<\s*({NUM}))"                      # range "a - b" or "< b"
    rf"(?:\s+(\S+))?\s*$",                                         # optional unit after the range
    re.IGNORECASE,
)


def parse_results(text: str) -> list[dict]:
    """Return one dict per result row found in the report text."""
    rows = []
    for line in text.splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        name, val, lab_flag, unit_a, lo, hi, lt, unit_b = m.groups()
        value = float(val)
        low = None if lt else float(lo)
        high = float(lt) if lt else float(hi)
        if low is not None and value < low:
            status = "low"
        elif value > high:
            status = "high"
        elif value == low or value == high:
            status = "at limit"
        else:
            status = "normal"
        rows.append({
            "test": name.strip(),
            "value": value,
            "unit": (unit_a or unit_b or "").strip(),
            "range": f"< {lt}" if lt else f"{lo} - {hi}",
            "status": status,
            "lab_flag": lab_flag or "",
        })
    return rows


def findings_table(rows: list[dict]) -> str:
    """Compact text table for the LLM prompt (keeps token use low)."""
    return "\n".join(
        f"- {r['test']}: {r['value']:g} {r['unit']} (range {r['range']}) -> {r['status']}"
        for r in rows
    )


def abnormal_list(rows: list[dict]) -> str:
    """Only the results outside their range (or exactly on a limit)."""
    out = [
        f"- {r['test']}: {r['value']:g} {r['unit']} (range {r['range']}) -> {r['status']}"
        for r in rows if r["status"] != "normal"
    ]
    return "\n".join(out) if out else "None: every parsed result is inside its reference range."
