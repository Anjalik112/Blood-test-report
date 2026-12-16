"""Deterministic lab-report parsing.

The LLM never decides whether a value is high or low. This module reads each result
row from the report text, uses the reference range printed on the report itself, and
flags it. The agents only explain these results in plain language.

A row is: <test name> <value> [lab flag] [unit] <range> [unit] [method ...]
where the range can be "a - b", "a-b", "a – b", "a to b", "< b", "<= b", "up to b",
"> a" or ">= a". Values may use thousands separators ("1,50,000" or "150,000").
Rows without a numeric value or a numeric range (e.g. "GLUCOSE NOT DETECTED") are
skipped: there is nothing to check them against.
"""
from __future__ import annotations

import re

# 1,50,000 / 150,000 / 13.2 / 9000
NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
FLAG_WORDS = {"low": "Low", "l": "Low", "high": "High", "h": "High",
              "borderline": "Borderline", "critical": "Critical", "*": "Flagged"}

NAME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 ()/.,'%&+-]*?[A-Za-z)%])\s+(" + NUM + r")(?=\s|$)")
RANGE_RE = re.compile(
    r"(?P<lo>" + NUM + r")\s*(?:-|–|—|to)\s*(?P<hi>" + NUM + r")"     # a - b
    r"|(?:<=|≤|<|up\s*to|upto)\s*(?P<lt>" + NUM + r")"                # < b
    r"|(?:>=|≥|>)\s*(?P<gt>" + NUM + r")",                            # > a
    re.IGNORECASE,
)
UNIT_RE = re.compile(r"^(?:[^\sA-Za-z0-9]|.*[/%^~µ³]|fl|pg|cumm|mg|g|iu|u|ratio|lakhs?|mill|thou)", re.IGNORECASE)
# Lines that look like rows but are not results (addresses, dates, page footers).
SKIP_NAME_RE = re.compile(r"\b(page|plot|floor|sector|road|pin|age|years?|date|reg|lab no|barcode|tel|mobile|phone)\b", re.IGNORECASE)


def to_number(text: str) -> float:
    return float(text.replace(",", ""))


def _fmt(text: str) -> str:
    return text.replace(",", "")


def parse_line(line: str) -> dict | None:
    """Parse one report line into a result row, or return None."""
    line = " ".join(line.replace(" ", " ").split())
    if ":" in line:
        return None
    m = NAME_RE.match(line)
    if not m:
        return None
    name, val = m.group(1).strip(), m.group(2)
    if SKIP_NAME_RE.search(name):
        return None
    rest = line[m.end():].strip()

    tokens = rest.split()
    lab_flag = ""
    if tokens and tokens[0].lower().strip("()") in FLAG_WORDS:
        lab_flag = FLAG_WORDS[tokens[0].lower().strip("()")]
        rest = rest[len(tokens[0]):].strip()

    r = RANGE_RE.search(rest)
    if not r:
        return None
    before = rest[:r.start()].strip()
    after = rest[r.end():].strip()
    # Anything between the value and the range must be a unit, not more numbers
    # (multi-column trend reports like "11.8 11.6 12.0 ... g/dl 12.0 - 15.0" are skipped).
    if before and (re.search(r"\d", before.replace("10^", "").replace("10~", "")) and not UNIT_RE.match(before)):
        return None
    if len(before.split()) > 1:
        return None

    unit = before
    if not unit and after:
        first = after.split()[0]
        if UNIT_RE.match(first):
            unit = first
    if not lab_flag and after:
        last = after.split()[-1].lower()
        if last in ("h", "l", "high", "low"):
            lab_flag = FLAG_WORDS[last]

    value = to_number(val)
    lo = hi = None
    if r.group("lo") is not None:
        lo, hi = to_number(r.group("lo")), to_number(r.group("hi"))
        if lo > hi:            # not a range (e.g. a date like 12-5)
            return None
        rng = f"{_fmt(r.group('lo'))} - {_fmt(r.group('hi'))}"
    elif r.group("lt") is not None:
        hi = to_number(r.group("lt"))
        rng = f"< {_fmt(r.group('lt'))}"
    else:
        lo = to_number(r.group("gt"))
        rng = f"> {_fmt(r.group('gt'))}"

    if lo is not None and value < lo:
        status = "low"
    elif hi is not None and value > hi:
        status = "high"
    elif value == lo or value == hi:
        status = "at limit"
    else:
        status = "normal"

    return {
        "test": name,
        "value": value,
        "unit": unit,
        "range": rng,
        "low": lo,
        "high": hi,
        "status": status,
        "lab_flag": lab_flag,
    }


def parse_results(text: str) -> list[dict]:
    """Return one dict per result row found in the report text (all pages).

    Lab reports repeat their header on every page; header lines contain ':' or no
    range, so they never become rows.
    """
    rows = []
    for line in text.splitlines():
        row = parse_line(line)
        if row:
            rows.append(row)
    return rows


def flag_disagreements(rows: list[dict]) -> list[dict]:
    """Rows where the lab printed Low/High but the range check says otherwise (worth a look)."""
    out = []
    for r in rows:
        if r["lab_flag"] in ("Low", "High") and r["lab_flag"].lower() != r["status"]:
            out.append(r)
    return out


def _line(r: dict) -> str:
    return f"- {r['test']}: {r['value']:g} {r['unit']} (range {r['range']}) -> {r['status']}".replace("  ", " ")


def findings_table(rows: list[dict]) -> str:
    """Compact text table for the LLM prompt (keeps token use low)."""
    return "\n".join(_line(r) for r in rows)


def abnormal_list(rows: list[dict]) -> str:
    """Only the results outside their range (or exactly on a limit)."""
    out = [_line(r) for r in rows if r["status"] != "normal"]
    return "\n".join(out) if out else "None: every parsed result is inside its reference range."
